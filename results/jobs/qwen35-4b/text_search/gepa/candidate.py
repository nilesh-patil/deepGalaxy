"""Ten requests per galaxy, one per question. Each request lists all ten questions, rotated so that its own
question comes first. The reply is ten capital letters separated by spaces, one per question in the listed order.
Each letter codes a split of that question's votes from the lettered table for its number of answers: two answers
in 10% steps, three in 25% steps, four in halves, six one whole share each. A dash "-" stands for a question no
volunteer was asked.

Readout. Each request is read only from its first written token: the expected value of the written percentages
over the first-token probabilities of its first question's grid letters. The dash is not read; dividing by the sum
removes its mass. The values are then clipped. So every question gets an expected-value readout, not the greedy
mode that biased the single-call text programs (b18a7002c4f4: 0.011 below its constant, but its constant sat at
0.311).

Training. The targets are deterministic nearest grid splits (largest remainder). Every pair supervises all ten
questions in about 20 target tokens. That is ten times the supervision of a one-letter pair per image pass, with
the same ten image passes per galaxy. 320 px, batch 2 x 4 (known to fit with these request lengths)."""

import math
import re
import string

import dspy

from search import program_api as api

IDEA = "Ten rotated-order requests per galaxy, each trained on all ten grid letters (dense per image pass, '-' for unasked); first letter read as expected value over letter probabilities."

CONFIG = {'image_size': 320, 'lora_rank': 32, 'lr': 0.0004, 'batch_size': 2, 'grad_accum': 4,
          'augment': 'flip_rot90'}

LETTERS = string.ascii_uppercase
ORDER = list(api.QUESTIONS)
MARK = "Reply with exactly ten answers"
ORDER_RE = re.compile(r"^Q(\d+) ([a-z-]+): ", re.M)
NOT_ASKED = "-"


def units(k):
    """How many equal parts the votes of a k-answer question are split into (at most 15 splits)."""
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


def rotated(i):
    return ORDER[i:] + ORDER[:i]


def instruction_text(order):
    sizes = sorted(set(len(a) for a in api.QUESTIONS.values()))
    lines = [
        "SDSS galaxy image. Galaxy Zoo volunteers answered up to ten questions about it; a follow-up was asked "
        "only of volunteers whose earlier answer led to it. For each question give the letter of the split of the "
        "votes (percent per answer, answers in the order listed) closest to the real one, from the table for its "
        "number of answers, or - if no volunteer was asked it.",
    ]
    for k in sizes:
        lines.append(f"{k} answers: " + table(k))
    lines.append("Questions, in this order:")
    for i, q in enumerate(order):
        lines.append(f"Q{i + 1} {q}: " + " / ".join(api.QUESTIONS[q]))
    lines.append(MARK + ", one per question in this order, separated by single spaces, nothing else.")
    return "\n".join(lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instruction_text(rotated(i))))
                    for i, q in enumerate(ORDER)}

    def forward(self, image):
        found = {}
        for q, answers in api.QUESTIONS.items():
            k = len(answers)
            n = units(k)
            grid = GRID[q]
            letters = list(LETTERS[:len(grid)])
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=2)
            sums = [0.0] * k
            seen = False
            for letter, comp in zip(letters, grid):
                p = probs.get(letter)
                if p is None:
                    continue
                seen = True
                for j, c in enumerate(comp):
                    sums[j] += p * percent(c, n) / 100.0
            found[q] = sums if seen else [None] * k
        return api.result(api.clip(api.normalise(api.values(found))))


def question_shares(question, fractions):
    """The volunteers' shares of one question (clipped, divided by their sum); None when nobody was asked it
    (fractions None); equal shares when they sum to 0."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return None
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def ten_lines(fractions):
    out = []
    for q, answers in api.QUESTIONS.items():
        shares = question_shares(q, fractions)
        if shares is None:
            shares = [1.0 / len(answers)] * len(answers)
        out.append(q + ": " + " ".join(a + "=" + str(int(round(100 * s))) for a, s in zip(answers, shares)))
    return "\n".join(out)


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


def answer_token(q, fractions):
    shares = question_shares(q, fractions)
    if shares is None:
        return NOT_ASKED
    return LETTERS[GRID[q].index(round_split(shares, units(len(shares))))]


def target_reply(request_text, fractions):
    """A request of this program (told by its text "Reply with exactly ten answers") lists the ten questions as
    lines "Q<i> <question>: ..."; it gets ten answers separated by single spaces, one per question in that listed
    order. Each answer is the capital letter of the grid split nearest the question's volunteer shares, by
    largest-remainder rounding of shares x parts (ties to the earlier answer). For a question nobody was asked
    for this galaxy (fractions None) the answer is a dash "-". Any other request gets the ten lines
    "<question>: <answer>=N ..." (whole percentages, equal shares where nobody was asked)."""
    if MARK not in request_text:
        return ten_lines(fractions)
    listed = sorted(ORDER_RE.findall(request_text), key=lambda t: int(t[0]))
    order = [name for _, name in listed if name in api.QUESTIONS]
    if len(order) != len(api.QUESTIONS) or set(order) != set(api.QUESTIONS):
        return ten_lines(fractions)
    return " ".join(answer_token(q, fractions) for q in order)
