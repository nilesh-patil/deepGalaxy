"""One short request per question, all ten questions for every galaxy (only those volunteers were asked are scored),
each reply one line of whole percentages read with api.parse_question, divided by their sum per question and
clipped. Replies are capped at 48 new tokens so the program stays fast. The optimisation step hands over the
zero-shot program, then runs dspy.GEPA (proposer as reflection model, api.metric with its feedback) on pool galaxies
to rewrite the per-question instructions, with a metric-call budget sized from a timed first evaluation."""

import random
import time

import dspy

from search import program_api as api

IDEA = "All ten questions, one short written-percentage call each (capped tokens), instructions rewritten by GEPA from metric feedback on the pool."

MAX_REPLY = 48
N_DEV = 16
N_TRAIN = 200

DESCRIBE = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it have features "
                          "or a disk, or is the image a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge, compared with the rest of the galaxy?",
    "how-rounded": "How rounded is it?",
    "bulge-shape": "Does the galaxy have a bulge at its centre? If so, what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "something-odd": "Is there anything odd about the galaxy?",
}


def instructions(question):
    text = DESCRIBE.get(question, f"the Galaxy Zoo question '{question}'.")
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{text} The answers were: {answers}. Estimate what percentage of volunteers chose each answer for "
            "this particular galaxy, judging from what you see in the image. Volunteers seldom all agree: unless "
            "the image is very clear, give the less likely answers some share too. Reply with exactly one line "
            "in this format and nothing else, each N a whole number from 0 to 100, the numbers adding up to 100:\n"
            + api.FORMAT_LINES[question])


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q)), max_tokens=MAX_REPLY)
                    for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q in api.QUESTIONS:
            try:
                reply = api.ask(self.ask[q], image)
            except Exception:
                continue
            found[q] = api.parse_question(reply or "", q)
        return api.result(api.clip(api.normalise(api.values(found))))


def score_metric(gold, pred, trace=None):
    return float(api.metric(gold, pred))


def evaluate(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=score_metric, num_threads=16,
                              display_progress=False, max_errors=len(devset) + 1)
    result = evaluator(program)
    value = getattr(result, "score", result)
    if isinstance(value, (tuple, list)):
        value = value[0]
    return float(value)


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(N_DEV, max(4, len(pool) // 2))
    devset, trainset = pool[:n_dev], pool[n_dev:n_dev + N_TRAIN]
    if len(trainset) < 3:
        return program

    start = time.time()
    try:
        evaluate(program, devset)
    except Exception:
        return program
    per_galaxy = max((time.time() - start) / n_dev, 0.05)

    budget = int(0.25 * max(api.time_left() - 60, 0) / per_galaxy)
    if budget < 2 * n_dev + 10:
        return program
    try:
        gepa = dspy.GEPA(metric=api.metric, reflection_lm=api.proposer_lm(), max_metric_calls=budget,
                         reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=0)
        best = gepa.compile(program, trainset=trainset, valset=devset)
    except Exception:
        return program
    api.handover(best)
    return best
