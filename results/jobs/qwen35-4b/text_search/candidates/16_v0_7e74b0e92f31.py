"""One request per galaxy, read greedily: the reply is ten capital letters separated by spaces, one per question
(smooth-or-featured first, then the rest of api.QUESTIONS). Each letter codes a split of that question's votes
over its answers: two answers in 10% steps, three in 20% steps, four in thirds, six one whole share each. Letter
A gives all votes to the first answer, and later letters move votes to later answers (the same order the code
lists them). The request carries no lookup tables, only a one-line description of the code, so it is short.

The target is the nearest split, by deterministic largest-remainder rounding. Each galaxy yields exactly one
short training pair that supervises all ten questions, which maximises the number of distinct galaxies the
adapter sees in 1200 s. The image is used at its native size (image_size None), in case resizing kept image
features from carrying over to scoring. Scoring is one greedy call of about 20 tokens per galaxy. Values are
the percentages of each read letter, each question divided by its sum and clipped. A letter that cannot be read
leaves its question without a value."""

import math
import string

import dspy

from search import program_api as api

IDEA = "Throughput: one short greedy request per galaxy (one training pair), ten deterministic grid letters with no tables, native image size, rank 32, lr 4e-4."

CONFIG = {'image_size': None, 'lora_rank': 32, 'lr': 0.0004, 'batch_size': 2, 'grad_accum': 4, 'warmup_steps': 30,
          'augment': 'flip_rot90'}

LETTERS = string.ascii_uppercase
FIRST = api.FIRST_QUESTION
ORDER = [FIRST] + [q for q in api.QUESTIONS if q != FIRST]
MARK = "Reply with exactly ten capital letters"
REPLY_TOKENS = 24


def units(k):
    """How many equal parts the votes of a k-answer question are split into (at most 21 splits)."""
    if k == 2:
        return 10
    if k == 3:
        return 5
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


def instruction_text():
    lines = [
        "SDSS galaxy image. Galaxy Zoo volunteers answered up to ten questions about it; a follow-up was asked "
        "only of volunteers whose earlier answer led to it. For each question write one capital letter coding "
        "the split of the votes over its answers: A puts all votes on the first answer, later letters move votes "
        "to later answers.",
        "Questions, in this order:",
    ]
    for i, q in enumerate(ORDER):
        lines.append(f"{i + 1} {q}: " + " / ".join(api.QUESTIONS[q]))
    lines.append(MARK + " separated by single spaces, nothing else.")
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
        vals = parse_letters(api.ask(self.ask, image))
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
