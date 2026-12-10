"""Each question is answered by picking one option from a grid of vote splits: two answers in steps of 10%,
three answers in steps of 25%. Questions with four or more answers list the answers themselves, read as the
answer of one volunteer picked at random. The fractions are the expected split over the model's probabilities
for the first written option letter (expected value over answer tokens), then each question is divided by its
sum and clipped. The earlier letter readouts measure how sure the model is of one answer. This readout asks for
the split itself, which should sit nearer the moderate fractions volunteers actually produce.

The option list sits in its own input field, so GEPA (short chained runs, each handing over its result) can
rewrite only the question text and cannot break the letter-to-split mapping. A rewrite is handed over only while
the instructions stay short enough not to endanger the scoring time."""

import random
import string

import dspy

from search import program_api as api

IDEA = "Pick-a-split readout (grid of vote splits per question, expected split over option-letter probabilities); GEPA rewrites only the question text, the option list is a fixed input field."

LETTERS = string.ascii_uppercase
GRID_STEP = {2: 10, 3: 25}
LENGTH_FACTOR = 2.2

SIG = api.GalaxyVotes.append("choices", dspy.InputField(desc="the options to choose from"), type_=str)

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


def splits(k):
    """The options of a question as percentage splits over its answers."""
    if k in GRID_STEP:
        step = GRID_STEP[k]
        units = 100 // step
        if k == 2:
            return [(i * step, 100 - i * step) for i in range(units + 1)]
        out = []
        for i in range(units, -1, -1):
            for j in range(units - i, -1, -1):
                out.append((i * step, j * step, 100 - (i + j) * step))
        return out
    return [tuple(100 if i == j else 0 for i in range(k)) for j in range(k)]


def choices_text(question):
    answers = api.QUESTIONS[question]
    k = len(answers)
    if k in GRID_STEP:
        lines = ["Each option is a split of the volunteers' answers, in percent of volunteers: "
                 + " / ".join(answers) + "."]
        for letter, split in zip(LETTERS, splits(k)):
            lines.append(f"{letter}) " + " / ".join(str(p) for p in split))
        lines.append("Pick the option closest to how the volunteers split. Reply with only its capital letter, "
                     "nothing else.")
    else:
        lines = ["The answers:"]
        for letter, answer in zip(LETTERS, answers):
            lines.append(f"{letter}) {answer}")
        lines.append("Think of one volunteer picked at random. Reply with only the capital letter of the answer "
                     "that volunteer gave, nothing else.")
    return "\n".join(lines)


def instructions(question):
    lines = [
        "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers, members of the "
        "public looking at this same small image, were asked a question about it. Volunteers often disagree, "
        "especially for faint, small or ambiguous galaxies, so their answers are usually split.",
        f"Question '{question}': " + HINTS.get(question, question.replace("-", " ") + "?"),
    ]
    if PARENTS.get(question):
        reached = " or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        lines.append(f"This question was only asked of volunteers who had answered {reached}; estimate how "
                     "those volunteers split.")
    return "\n".join(lines)


OPTIONS = {q: (list(LETTERS[:len(splits(len(a)))]), splits(len(a))) for q, a in api.QUESTIONS.items()}
CHOICES = {q: choices_text(q) for q in api.QUESTIONS}


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(SIG.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        k = len(api.QUESTIONS[question])
        letters, grid = OPTIONS[question]
        probs = api.ask_probabilities(self.ask[question], image, letters, max_tokens=4,
                                      choices=CHOICES[question])
        weight = 0.0
        acc = [0.0] * k
        for letter, split in zip(letters, grid):
            p = probs.get(letter)
            if p is None:
                continue
            weight += p
            for i in range(k):
                acc[i] += p * split[i] / 100
        if weight <= 0:
            return [api.NO_VALUE] * k
        return acc  # expected split; divided by its sum below

    def forward(self, image):
        found = {q: self.read(q, image) for q in api.QUESTIONS}
        return api.result(api.clip(api.normalise(api.values(found))))


def instruction_length(program):
    return sum(len(p.signature.instructions) for _, p in program.named_predictors())


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(0).shuffle(pool)
    n_val = min(24, max(3, len(pool) // 4))
    valset = pool[:n_val]
    trainset = pool[n_val:n_val + 300]
    limit = LENGTH_FACTOR * instruction_length(program)
    best = program
    run = 0
    while api.time_left() > 220:
        run += 1
        try:
            gepa = dspy.GEPA(
                metric=api.metric,
                reflection_lm=api.proposer_lm(),
                max_metric_calls=n_val + 60,
                reflection_minibatch_size=3,
                num_threads=16,
                track_stats=False,
                seed=run,
            )
            found = gepa.compile(best, trainset=trainset, valset=valset)
        except Exception:
            break
        if instruction_length(found) <= limit:
            best = found
            api.handover(best)
    return best
