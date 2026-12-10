"""Per-question lettered multiple choice, all ten questions asked, vote fractions read from first-token
probabilities over the answer letters and divided by their sum (the best candidate's readout). The first
question, smooth-or-featured, is scored on every galaxy and holds the most cells. It is asked a second time with
its answers listed in reverse order. The two readings, each divided by its sum, are averaged place by place (the
plain mean of two calls). A preference for the letter 'A' or the first-listed answer, and part of the
over-confidence of a single reading, cancel out. Asking every question twice was too slow before; this adds only
one call per galaxy (eleven in all).

Chained whole-program GEPA (short runs from the previous best, handing over after each) rewrites the eleven
instructions, both orderings included. A rewrite is kept only while the instructions stay under a length guard,
for the scoring time."""

import random
import string

import dspy

from search import program_api as api

IDEA = "Letter-probability readout (all ten) plus a reversed-order second reading of smooth-or-featured, plain mean of the two; chained GEPA on all eleven instructions with a length guard."

LETTERS = string.ascii_uppercase
LENGTH_FACTOR = 1.5
REVERSED = (api.FIRST_QUESTION,)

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


def instructions(question, answers):
    lines = [
        "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers, members of the "
        "public looking at this same small image, were asked a question about it. Volunteers often disagree, "
        "especially for faint, small or ambiguous galaxies.",
        f"Question '{question}': " + HINTS.get(question, question.replace("-", " ") + "?"),
    ]
    if PARENTS.get(question):
        reached = " or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        lines.append(f"This question was only asked of volunteers who had answered {reached}; answer as one of "
                     "those volunteers would.")
    lines.append("The answers:")
    for letter, answer in zip(LETTERS, answers):
        lines.append(f"{letter}) {answer}")
    lines.append("Think of one volunteer picked at random. Reply with only the single capital letter of the "
                 "answer that volunteer gave, nothing else.")
    return "\n".join(lines)


def predictor(question, answers):
    return dspy.Predict(api.GalaxyVotes.with_instructions(instructions(question, answers)))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: predictor(q, tuple(a)) for q, a in api.QUESTIONS.items()}
        self.ask_reversed = {q: predictor(q, tuple(reversed(api.QUESTIONS[q]))) for q in REVERSED}

    def read(self, pred, image, answers):
        letters = list(LETTERS[:len(answers)])
        probs = api.ask_probabilities(pred, image, letters, max_tokens=4)
        return {a: probs.get(letter) for a, letter in zip(answers, letters)}

    def forward(self, image):
        first = {}
        for q, answers in api.QUESTIONS.items():
            by_answer = self.read(self.ask[q], image, tuple(answers))
            first[q] = [by_answer[a] for a in answers]
        second = {}
        for q in REVERSED:
            by_answer = self.read(self.ask_reversed[q], image, tuple(reversed(api.QUESTIONS[q])))
            second[q] = [by_answer[a] for a in api.QUESTIONS[q]]
        readings = [api.normalise(api.values(first)), api.normalise(api.values(second))]
        return api.result(api.clip(api.mean(readings)))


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
    while api.time_left() > 200:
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
