"""One request per galaxy. The reply is ten capital letters separated by spaces, one per question in a fixed
order (smooth-or-featured first, then the rest of api.QUESTIONS). Each letter names a split of that question's
votes from a lettered grid listed in the request: two answers in 10% steps, three in 25% steps, four in halves,
six one whole share each. The training target is the grid split nearest to the true shares, found by
largest-remainder rounding. It is deterministic, so there is no dither noise in the targets. Every training pass
of an image carries all ten questions in about 11 target tokens.

The program makes the same request twice: once read as first-token letter probabilities, once greedily. Each
galaxy therefore yields two training pairs instead of the ten image passes of the per-question programs, and
several times more galaxies reach the adapter in the 1200 s.

Readout. smooth-or-featured is the expected value of the written percentages over the first-token letter
probabilities. The other nine questions are the percentages of the letters in the greedy reply. No sampling is
used, so scoring is two short calls per galaxy. Each question is divided by its sum and clipped. A letter that
cannot be read leaves its question without a value."""

import math
import string

import dspy

from search import program_api as api

IDEA = "Single call, ten deterministic nearest-grid-split letters (dense, low-noise target); Q1 from letter-probability expected value, rest greedy; 320 px."

CONFIG = {'image_size': 320, 'lora_rank': 32, 'lr': 0.0004, 'batch_size': 2, 'grad_accum': 4, 'warmup_steps': 30,
          'augment': 'flip_rot90'}

LETTERS = string.ascii_uppercase
FIRST = api.FIRST_QUESTION
ORDER = [FIRST] + [q for q in api.QUESTIONS if q != FIRST]
MARK = "Reply with exactly ten capital letters"
REPLY_TOKENS = 24


def units(k):
    """How many equal parts the votes of a k-answer question are split into."""
    if k == 2:
        return 10
    if k == 3:
        return 4
    if k == 4:
        return 2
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
        "SDSS galaxy image. Galaxy Zoo volunteers answered up to ten questions about it; a follow-up was asked "
        "only of volunteers whose earlier answer led to it. For each question give the letter of the split of the "
        "votes (percent per answer, answers in the order listed) closest to the real one, from the table for its "
        "number of answers.",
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
    """A reply of ten letters -> 30 values: the i-th whitespace-separated token (stripped of punctuation) read as
    a letter of the i-th question's grid (in ORDER); a question whose token is missing or not one of its letters
    stays without a value."""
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
        k = len(api.QUESTIONS[FIRST])
        n = units(k)
        grid = GRID[FIRST]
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
        vals = parse_letters(api.ask(self.ask, image))
        if seen:
            vals[api.question_slice(FIRST)] = sums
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


def round_split(shares, n):
    """Largest-remainder rounding of shares to n whole parts (ties to the earlier answer)."""
    raw = [s * n for s in shares]
    base = [int(math.floor(r + 1e-9)) for r in raw]
    rest = max(0, min(len(raw), n - sum(base)))
    order = sorted(range(len(raw)), key=lambda j: (-(raw[j] - base[j]), j))
    for j in order[:rest]:
        base[j] += 1
    while sum(base) > n:
        j = max(range(len(base)), key=lambda i: base[i])
        base[j] -= 1
    return tuple(base)


def grid_letter(q, fractions):
    shares = question_shares(q, fractions)
    return LETTERS[GRID[q].index(round_split(shares, units(len(shares))))]


def target_reply(request_text, fractions):
    """The request of this program (told by its text "Reply with exactly ten capital letters") gets ten capital
    letters separated by single spaces, one per question in ORDER (smooth-or-featured first, then the others of
    api.QUESTIONS). Each letter is the grid split nearest the question's volunteer shares, by largest-remainder
    rounding of shares x parts (ties to the earlier answer). For a question nobody was asked for this galaxy
    (fractions None) the letter is the same rounding of equal shares (1/k each). Any other request gets the ten
    lines "<question>: <answer>=N ..." (whole percentages, equal shares where nobody was asked)."""
    if MARK not in request_text:
        return ten_lines(fractions)
    return " ".join(grid_letter(q, fractions) for q in ORDER)
