"""One call per question (all ten asked). Each request is short: the question, its answers, and one line listing a
lettered grid of splits of the votes (yes/no in 10% steps, three answers in 25% steps, four in thirds, six one
whole share each). The model replies with one letter. The question's values are the expected value of the
written percentages over the model's first-token letter probabilities, divided by their sum and clipped.

Two changes from the earlier grid runs, which all sat at their constant answer:
(1) The target is the nearest grid split, by deterministic largest-remainder rounding, not a hashed dither, so
the target has no added noise.
(2) The image is used at its native size (image_size None, no resize). This tests whether a difference between
training-time and serving-time image preparation kept the adapter from carrying image features into scoring.
Batch 2 with accumulation 4 and gradient checkpointing keep the larger image within the L4."""

import math
import re
import string

import dspy

from search import program_api as api

IDEA = "Per-question deterministic nearest-grid letter, expected-value readout, native image size (no resize), grad checkpointing: tests a resize mismatch behind the collapse."

CONFIG = {'image_size': None, 'lora_rank': 32, 'lr': 0.0003, 'batch_size': 2, 'grad_accum': 4,
          'grad_checkpoint': True, 'warmup_steps': 30, 'augment': 'flip_rot90'}

LETTERS = string.ascii_uppercase
QUESTION_RE = re.compile(r"Question: ([a-z-]+)\.")

PARENTS = {}
for parent_answer, follow_ups in api.FOLLOW_UP.items():
    for follow_up in follow_ups:
        PARENTS.setdefault(follow_up, []).append(parent_answer)

HINTS = {
    "smooth-or-featured": "Smooth and round, featured or a disk, or a star/artifact?",
    "disk-edge-on": "Is it a disk seen edge-on?",
    "has-spiral-arms": "Any spiral arms?",
    "bar": "A bar through the centre?",
    "bulge-size": "How prominent is the central bulge?",
    "something-odd": "Anything odd (ring, lens, merger, dust lane, irregular)?",
    "how-rounded": "How rounded: completely, in between, or cigar-shaped?",
    "bulge-shape": "Shape of the bulge of the edge-on disk?",
    "spiral-winding": "How tightly wound are the arms?",
    "spiral-arm-count": "How many spiral arms?",
}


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


def instructions(question):
    answers = api.QUESTIONS[question]
    n = units(len(answers))
    lines = [f"SDSS galaxy image. Galaxy Zoo volunteers were asked. Question: {question}. {HINTS[question]}"]
    if PARENTS.get(question):
        lines.append("Asked only after " + " or ".join(f"{q}={a}" for q, a in PARENTS[question]) + ".")
    lines.append("Answers: " + " / ".join(answers) + ". Closest split of the votes (percent per answer, same order):")
    lines.append(" ".join(letter + "=" + "/".join(str(percent(c, n)) for c in comp)
                          for letter, comp in zip(LETTERS, GRID[question])))
    lines.append("Reply with one letter.")
    return "\n".join(lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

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


def target_reply(request_text, fractions):
    """A request about one question (told by its text "Question: <name>.") gets one capital letter: the grid
    split nearest the volunteers' shares, by largest-remainder rounding of shares x parts (ties to the earlier
    answer). For a question nobody was asked for this galaxy (fractions None) the letter is the same rounding of
    equal shares (1/k each). A request of no known question gets the ten lines "<question>: <answer>=N ..."
    (whole percentages, equal shares where nobody was asked)."""
    m = QUESTION_RE.search(request_text)
    if m is None or m.group(1) not in api.QUESTIONS:
        return ten_lines(fractions)
    q = m.group(1)
    shares = question_shares(q, fractions)
    return LETTERS[GRID[q].index(round_split(shares, units(len(shares))))]
