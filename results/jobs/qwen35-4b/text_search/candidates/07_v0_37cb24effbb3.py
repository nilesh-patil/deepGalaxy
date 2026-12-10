"""One call per question (all ten asked). Each request lists a lettered grid of splits of the votes over the
question's answers (yes/no in 10% steps; three answers in 25% steps; four in thirds; six answers one whole share
each). The model replies with one letter, and the question's values are the expected value of the written
percentages over the model's first-token letter probabilities, divided by their sum and clipped. The training
target is the grid split reached from the true fractions by a fixed systematic rounding (unbiased on average).
Same program as the best candidate so far (0.2830, barely below its constant 0.2852), which looked starved of
training signal: here a 224 px image (about a quarter of the image tokens of 448 px), batch 8 and lr 1e-3 with
rank 32 let far more galaxies through in 1200 s and move faster away from the constant answer; the dither offset
is hashed with a finaliser so it is well mixed."""

import math
import re
import string

import dspy

from search import program_api as api

IDEA = "Grid-split letters with expected-value readout (best so far) at 224 px, batch 8, rank 32, lr 1e-3: test whether throughput and step size break the collapse to the constant."

CONFIG = {'image_size': 224, 'lora_rank': 32, 'lr': 0.001, 'batch_size': 8, 'grad_accum': 1, 'warmup_steps': 40,
          'augment': 'flip_rot90'}

LETTERS = string.ascii_uppercase
QUESTION_RE = re.compile(r"Question: ([a-z-]+)\.")
MASK = 0xFFFFFFFF

PARENTS = {}
for parent_answer, follow_ups in api.FOLLOW_UP.items():
    for follow_up in follow_ups:
        PARENTS.setdefault(follow_up, []).append(parent_answer)

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk or features, does it show features or a disk, or is the image a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on (a thin line or flat ellipse seen from the side)?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar (a straight elongated feature) through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd (a ring, lens, disturbance, dust lane, irregular shape, merger, overlapping object)?",
    "how-rounded": "How rounded is the galaxy: completely round, in between, or cigar-shaped?",
    "bulge-shape": "Seen edge-on, does the galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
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
    lines = [
        "This is a colour image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers looking at "
        "this image were asked a question about it; they often disagree.",
        f"Question: {question}. " + HINTS.get(question, question.replace("-", " ") + "?"),
    ]
    if PARENTS.get(question):
        reached = " or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        lines.append(f"It was asked only of volunteers who had answered {reached}.")
    lines.append("Answers, in this order: " + " / ".join(answers) + ".")
    lines.append("Which split of the votes (percent choosing each answer, in that order) is closest to the real one?")
    for letter, comp in zip(LETTERS, GRID[question]):
        lines.append(letter + ") " + "/".join(str(percent(c, n)) for c in comp))
    lines.append("Reply with only the single capital letter of that split, nothing else.")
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


def target_reply(request_text, fractions):
    """A request about one question (told by its line "Question: <name>.") gets one capital letter: the grid
    split reached from the volunteers' shares by systematic rounding. The cumulative shares are multiplied by the
    number of parts, and each boundary is rounded down after adding one offset u in [0, 1). u is a fixed hash of
    the question name and the galaxy's fractions written out, so the letter is a fixed function of the arguments,
    and on average over galaxies the split equals the shares. For a question nobody was asked for this galaxy
    (fractions None) the split is rounded the same way from equal shares (1/k each). A request of no known
    question gets the ten lines "<question>: <answer>=N ..." (whole percentages, equal shares where nobody was
    asked)."""
    m = QUESTION_RE.search(request_text)
    if m is None or m.group(1) not in api.QUESTIONS:
        return ten_lines(fractions)
    q = m.group(1)
    shares = question_shares(q, fractions)
    k = len(shares)
    n = units(k)
    key = q + "|" + repr([None if v is None else round(v, 6) for v in fractions])
    u = fixed_offset(key)
    counts, prev, cum = [], 0, 0.0
    for j, s in enumerate(shares):
        cum += s
        edge = n if j == k - 1 else min(n, max(prev, int(math.floor(n * cum + u))))
        counts.append(edge - prev)
        prev = edge
    return LETTERS[GRID[q].index(tuple(counts))]
