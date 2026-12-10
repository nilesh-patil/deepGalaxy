"""The first four questions of the tree (smooth-or-featured, how-rounded, disk-edge-on, has-spiral-arms) are
asked as one question: what kind of object is this, with seven options (a smooth galaxy that is completely
round, in between, or cigar-shaped; an edge-on disk; a disk not edge-on with or without spiral arms; a star or
artifact). Each option fixes one answer of the questions it reaches. The value of an answer is the expected value
over the option-letter probabilities of 'the option gives this answer', then each question is divided by its
sum. The follow-up questions are thus answered coherently with their parents, as a volunteer walking the tree
would, and in one call. The other six questions are lettered choices read the same way (one volunteer at
random). That makes seven calls per galaxy instead of ten.

Options and reply rules sit in a fixed input field; GEPA (short chained runs, handing over after each) rewrites
only the question texts, under a length guard for the scoring time."""

import random
import string

import dspy

from search import program_api as api

IDEA = "Top of the tree as one seven-way object-type choice (option probabilities give smooth-or-featured, how-rounded, disk-edge-on, has-spiral-arms at once); six lettered questions for the rest; GEPA on question texts."

LETTERS = string.ascii_uppercase
LENGTH_FACTOR = 2.2
JOINT = "kind-of-object"
SOF = api.FIRST_QUESTION
ROUND = "how-rounded"
EDGE = "disk-edge-on"
SPIRAL = "has-spiral-arms"
FOLDED = (SOF, ROUND, EDGE, SPIRAL)

SIG = api.GalaxyVotes.append("choices", dspy.InputField(desc="the options to choose from"), type_=str)

PARENTS = {}
for parent_answer, follow_ups in api.FOLLOW_UP.items():
    for follow_up in follow_ups:
        PARENTS.setdefault(follow_up, []).append(parent_answer)

HINTS = {
    "bar": "Is there a sign of a bar (a straight elongated feature) through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd (a ring, lens, disturbance, dust lane, irregular shape, merger, overlapping object)?",
    "bulge-shape": "Seen edge-on, does the galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def index(question, answer):
    return list(api.QUESTIONS[question]).index(answer)


def joint_options():
    """(option text, {question: answer index}) for each option of the folded question."""
    smooth = index(SOF, "smooth")
    featured = index(SOF, "featured-or-disk")
    artifact = index(SOF, "artifact")
    yes_edge, no_edge = index(EDGE, "yes"), index(EDGE, "no")
    yes_spiral, no_spiral = index(SPIRAL, "yes"), index(SPIRAL, "no")
    opts = []
    for i, shape in enumerate(api.QUESTIONS[ROUND]):
        opts.append((f"a smooth galaxy with no disk or features; its shape: {shape.replace('-', ' ')}",
                     {SOF: smooth, ROUND: i}))
    opts.append(("a disk galaxy seen edge-on (a thin line or flat ellipse seen from the side)",
                 {SOF: featured, EDGE: yes_edge}))
    opts.append(("a disk or featured galaxy, not edge-on, with spiral arms",
                 {SOF: featured, EDGE: no_edge, SPIRAL: yes_spiral}))
    opts.append(("a disk or featured galaxy, not edge-on, with no spiral arms",
                 {SOF: featured, EDGE: no_edge, SPIRAL: no_spiral}))
    opts.append(("a star, an artifact or a bad image rather than a galaxy", {SOF: artifact}))
    return opts


JOINT_OPTIONS = joint_options()
JOINT_LETTERS = list(LETTERS[:len(JOINT_OPTIONS)])
REST = [q for q in api.QUESTIONS if q not in FOLDED]

PREAMBLE = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers, members of "
            "the public looking at this same small image, were asked questions about it. Volunteers often "
            "disagree, especially for faint, small or ambiguous galaxies.")


def instructions(question):
    if question == JOINT:
        return (PREAMBLE + "\nQuestion: what kind of object is this? Smooth galaxies show no disk, arms or "
                "other features and differ in how round they look; disk galaxies show a disk or features and "
                "are seen either edge-on or more face-on, with or without spiral arms.")
    lines = [PREAMBLE, f"Question '{question}': " + HINTS.get(question, question.replace("-", " ") + "?")]
    if PARENTS.get(question):
        reached = " or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        lines.append(f"This question was only asked of volunteers who had answered {reached}; answer as one of "
                     "those volunteers would.")
    return "\n".join(lines)


def choices_text(question):
    if question == JOINT:
        lines = ["The options:"]
        for letter, (text, _) in zip(JOINT_LETTERS, JOINT_OPTIONS):
            lines.append(f"{letter}) {text}")
        lines.append("Think of one volunteer picked at random. Reply with only the capital letter of the option "
                     "that volunteer would pick, nothing else.")
        return "\n".join(lines)
    lines = ["The answers:"]
    for letter, answer in zip(LETTERS, api.QUESTIONS[question]):
        lines.append(f"{letter}) {answer}")
    lines.append("Think of one volunteer picked at random. Reply with only the capital letter of the answer that "
                 "volunteer gave, nothing else.")
    return "\n".join(lines)


CHOICES = {q: choices_text(q) for q in [JOINT] + REST}


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(SIG.with_instructions(instructions(q))) for q in [JOINT] + REST}

    def folded(self, image):
        probs = api.ask_probabilities(self.ask[JOINT], image, JOINT_LETTERS, max_tokens=4, choices=CHOICES[JOINT])
        acc = {q: [0.0] * len(api.QUESTIONS[q]) for q in FOLDED}
        for letter, (_, gives) in zip(JOINT_LETTERS, JOINT_OPTIONS):
            p = probs.get(letter)
            if p is None:
                continue
            for q, i in gives.items():
                acc[q][i] += p  # expected value of "this option gives answer i" over the option letters
        found = {}
        for q, vals in acc.items():
            if sum(vals) > 0:
                found[q] = vals  # divided by its sum below
            else:
                found[q] = [api.NO_VALUE] * len(vals)
        return found

    def forward(self, image):
        found = self.folded(image)
        for q in REST:
            letters = list(LETTERS[:len(api.QUESTIONS[q])])
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=4, choices=CHOICES[q])
            found[q] = [probs.get(letter) for letter in letters]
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
