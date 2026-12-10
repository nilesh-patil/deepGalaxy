"""One call per question (all ten asked). Each request is short. It names the question and its answers. It lists
a lettered grid of splits of the votes: yes/no in 10% steps, three answers in 25% steps, four answers in halves,
six answers one whole share each. One more letter after the grid means "not asked": no volunteer's earlier answer
led to this question. The model replies with one letter.

The question's values are the expected value of the written percentages over the model's first-token
probabilities of the grid letters only. The "not asked" letter is not read, and dividing by the sum removes its
mass. The values are then clipped.

The target is the grid split nearest the volunteers' shares, by deterministic largest-remainder rounding. That is
the most informative per-question target so far (5850629ad2c1, 0.0054 below its constant). The change is a
question nobody was asked for a galaxy. Every earlier file trained it toward equal shares, which pulls the
readout of asked galaxies toward 1/k. Its constant-answer score sat well above the 0.279 of the mean vote
fractions. Here such a question is trained to the "not asked" letter instead. The grid letters then learn the
shares among galaxies where the question was asked, which is what is scored. The "not asked" letter also adds a
morphology signal (is this branch reached) that must come from the image. Native image size, batch 2 x 4 with
gradient checkpointing (known to fit)."""

import math
import re
import string

import dspy

from search import program_api as api

IDEA = "Per-question nearest-grid letter + expected-value readout, with an extra 'not asked' letter as target for unasked questions (removes the pull toward 1/k); native size."

CONFIG = {'image_size': None, 'lora_rank': 32, 'lr': 0.0004, 'batch_size': 2, 'grad_accum': 4,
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


def not_asked_letter(question):
    return LETTERS[len(GRID[question])]


def instructions(question):
    answers = api.QUESTIONS[question]
    n = units(len(answers))
    lines = [f"SDSS galaxy image. Galaxy Zoo volunteers were asked. Question: {question}. {HINTS[question]}"]
    if PARENTS.get(question):
        lines.append("Asked only after " + " or ".join(f"{q}={a}" for q, a in PARENTS[question]) + ".")
    lines.append("Answers: " + " / ".join(answers) + ". Closest split of the votes (percent per answer, same order):")
    lines.append(" ".join(letter + "=" + "/".join(str(percent(c, n)) for c in comp)
                          for letter, comp in zip(LETTERS, GRID[question])))
    lines.append(not_asked_letter(question) + "=not asked (no volunteer's earlier answer led to this question).")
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


def target_reply(request_text, fractions):
    """A request about one question (told by its text "Question: <name>.") gets one capital letter. If volunteers
    were asked the question for this galaxy, it is the grid split nearest their shares, by largest-remainder
    rounding of shares x parts (ties to the earlier answer). If nobody was asked it (fractions None), it is
    the "not asked" letter, the letter right after the grid's last letter. A request of no known question gets
    the ten lines "<question>: <answer>=N ..." (whole percentages, equal shares where nobody was asked)."""
    m = QUESTION_RE.search(request_text)
    if m is None or m.group(1) not in api.QUESTIONS:
        return ten_lines(fractions)
    q = m.group(1)
    shares = question_shares(q, fractions)
    if shares is None:
        return not_asked_letter(q)
    return LETTERS[GRID[q].index(round_split(shares, units(len(shares))))]
