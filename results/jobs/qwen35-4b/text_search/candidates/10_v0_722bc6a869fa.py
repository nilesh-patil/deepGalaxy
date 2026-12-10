"""One request per galaxy. The reply is ten capital letters separated by spaces, one per question in the order
of api.QUESTIONS. Each letter names a split of that question's votes from a lettered grid in the request: two
answers in 10% steps, three in 25% steps, four in thirds, six one whole share each. The training target is the
grid split reached from the true shares by a fixed systematic rounding (unbiased on average). So every training
pass of an image carries all ten questions in about 11 target tokens. The per-question programs spent ten image
passes per galaxy; this one spends one, and sees roughly ten times more galaxies in 1200 s.

Readout. smooth-or-featured, the first letter, is the expected value of the written percentages over the model's
first-token letter probabilities. Every other question is the plain mean, over six sampled replies (T=1, the
harness's seeds), of the percentages the reply's letter for it denotes; this approximates the expected value, not
the greedy mode that made the ten-line text route collapse. The replies are capped at 24 new tokens, so sampling
stays cheap. Each question is divided by its sum and clipped. A letter that cannot be read leaves its question
without a value in that reply."""

import math
import re
import string

import dspy

from search import program_api as api

IDEA = "Single call, ten grid-split letters per galaxy (dense, 11-token target); Q1 from letter-probability expected value, others from the mean of six short sampled replies; 288 px."

CONFIG = {'image_size': 288, 'lora_rank': 32, 'lr': 0.0004, 'batch_size': 2, 'grad_accum': 4,
          'augment': 'flip_rot90'}

LETTERS = string.ascii_uppercase
ORDER = list(api.QUESTIONS)
MARK = "Reply with exactly ten capital letters"
N_SAMPLES = 6
REPLY_TOKENS = 24
MASK = 0xFFFFFFFF


def units(k):
    """How many equal parts the votes of a k-answer question are split into (at most 20 splits)."""
    if k == 2:
        return 10
    if k == 3:
        return 4
    if k == 4:
        return 3
    return 1


def compositions(n, k):
    """All ways of writing n as k ordered non-negative whole numbers, the first answer's share falling."""
    if k == 1:
        return [(n,)]
    out = []
    for first in range(n, -1, -1):
        for rest in compositions(n - first, k - 1):
            out.append((first,) + rest)
    return out


GRID = {q: compositions(units(len(a)), len(a)) for q, a in api.QUESTIONS.items()}


def percent(count, n):
    return int(round(100 * count / n))


def table(k):
    n = units(k)
    return " ".join(letter + "=" + "/".join(str(percent(c, n)) for c in comp)
                    for letter, comp in zip(LETTERS, compositions(n, k)))


def instruction_text():
    sizes = sorted(set(len(a) for a in api.QUESTIONS.values()))
    lines = [
        "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to ten "
        "questions about it; a follow-up question was asked only of volunteers whose earlier answer led to it. "
        "For each question pick the split of the votes (percent of the volunteers asked who chose each answer, "
        "answers in the order listed) closest to the real one, as a letter from the table for its number of "
        "answers.",
    ]
    for k in sizes:
        lines.append(f"{k} answers: " + table(k))
    lines.append("Questions, in this order:")
    for i, q in enumerate(ORDER):
        lines.append(f"{i + 1} {q}: " + " / ".join(api.QUESTIONS[q]))
    lines.append(MARK + " separated by single spaces, one per question in this order, nothing else.")
    return "\n".join(lines)


def letter_values(q, letter):
    grid = GRID[q]
    if len(letter) != 1 or letter not in LETTERS[:len(grid)]:
        return None
    n = units(len(api.QUESTIONS[q]))
    return [percent(c, n) / 100.0 for c in grid[LETTERS.index(letter)]]


def parse_letters(text):
    """A reply of ten letters -> 30 values: the i-th whitespace-separated token (stripped of punctuation) read
    as a letter of the i-th question's grid; a question whose token is missing or not one of its letters stays
    without a value."""
    tokens = [t.strip(".,;:()[]") for t in (text or "").split()]
    found = {}
    for i, q in enumerate(ORDER):
        if i < len(tokens):
            v = letter_values(q, tokens[i])
            if v is not None:
                found[q] = v
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = dspy.Predict(api.GalaxyVotes.with_instructions(instruction_text()), max_tokens=REPLY_TOKENS)

    def forward(self, image):
        first = ORDER[0]
        k = len(api.QUESTIONS[first])
        n = units(k)
        grid = GRID[first]
        letters = list(LETTERS[:len(grid)])
        probs = api.ask_probabilities(self.ask, image, letters, max_tokens=2)
        sums = [0.0] * k
        seen = False
        for letter, comp in zip(letters, grid):
            p = probs.get(letter)
            if p is None:
                continue
            seen = True
            for j, c in enumerate(comp):
                sums[j] += p * percent(c, n) / 100.0

        replies = api.ask_samples(self.ask, image, N_SAMPLES, temperature=1.0)
        vals = api.mean([parse_letters(r) for r in replies])
        s = api.question_slice(first)
        vals[s] = sums if seen else [None] * k
        return api.result(api.clip(api.normalise(vals)))


def question_shares(question, fractions):
    """The volunteers' shares of one question (clipped, divided by their sum); equal shares when nobody was
    asked it (fractions None) or the shares sum to 0."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def ten_lines(fractions):
    return "\n".join(q + ": " + " ".join(a + "=" + str(int(round(100 * s)))
                                         for a, s in zip(answers, question_shares(q, fractions)))
                     for q, answers in api.QUESTIONS.items())


def fixed_offset(text):
    """A number in [0, 1) that is a fixed function of ``text``: the 32-bit FNV-1a hash of its UTF-8 bytes,
    passed through the murmur3 32-bit finaliser, divided by 2**32."""
    h = 2166136261
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & MASK
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & MASK
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & MASK
    h ^= h >> 16
    return h / 4294967296.0


def grid_letter(q, fractions):
    shares = question_shares(q, fractions)
    k = len(shares)
    n = units(k)
    u = fixed_offset(q + "|" + repr([None if v is None else round(v, 6) for v in fractions]))
    counts, prev, cum = [], 0, 0.0
    for j, s in enumerate(shares):
        cum += s
        edge = n if j == k - 1 else min(n, max(prev, int(math.floor(n * cum + u))))
        counts.append(edge - prev)
        prev = edge
    return LETTERS[GRID[q].index(tuple(counts))]


def target_reply(request_text, fractions):
    """The request of this program (told by its text "Reply with exactly ten capital letters") gets ten capital
    letters separated by single spaces, one per question in the order of api.QUESTIONS. Each letter is the grid
    split reached from that question's volunteer shares by systematic rounding. The cumulative shares are
    multiplied by the number of parts, and each boundary is rounded down after adding one offset u in [0, 1).
    u is a fixed hash of the question name and the galaxy's fractions written out, so the text is a fixed
    function of the arguments, and on average over galaxies the split equals the shares. For a question nobody
    was asked for this galaxy (fractions None) the letter is rounded the same way from equal shares (1/k each).
    Any other request gets the ten lines "<question>: <answer>=N ..." (whole percentages, equal shares where
    nobody was asked)."""
    if MARK not in request_text:
        return ten_lines(fractions)
    return " ".join(grid_letter(q, fractions) for q in ORDER)
