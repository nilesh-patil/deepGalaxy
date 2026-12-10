"""One short request per question, walking the question tree (every answer the reply did not rule out is
followed), each reply one line of whole percentages read with api.parse_question, divided by their sum per
question and clipped. The optimisation step hands over the zero-shot program, then runs dspy.GEPA in timed rounds
(proposer as reflection model, api.metric with its feedback), each round continuing from the last round's best
program on a fresh slice of the pool, handing over after every round so a round cut off by the clock loses
nothing earlier."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Per-question written percentages along the tree; GEPA rewrites the ten instructions in several timed rounds using most of the optimisation clock."

MAX_REPLY = 40
N_DEV = 16
N_TRAIN = 240
RESERVE = 40
ROUND_SECONDS = 450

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
            "this particular galaxy, judging from what you see in the image. Volunteers seldom all agree, and "
            "small or faint galaxies split them more evenly: unless the image is very clear, give the less likely "
            "answers a real share too. Reply with exactly one line in this format and nothing else, each N a whole "
            "number from 0 to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question])


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q)), max_tokens=MAX_REPLY)
                    for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            try:
                reply = api.ask(self.ask[q], image)
            except Exception:
                reply = ""
            vals = api.parse_question(reply or "", q)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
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
    devset, rest = pool[:n_dev], pool[n_dev:]
    if len(rest) < 3:
        return program

    start = time.time()
    try:
        evaluate(program, devset)
    except Exception:
        return program
    per_galaxy = max((time.time() - start) / n_dev, 0.05)

    best, rnd = program, 0
    while True:
        span = min(api.time_left() - RESERVE, ROUND_SECONDS)
        if span < 60:
            break
        budget = int(span / (0.9 * per_galaxy + 1.0))
        if budget < 2 * n_dev + 10:
            break
        rnd += 1
        trainset = list(rest)
        random.Random(rnd).shuffle(trainset)
        trainset = trainset[:N_TRAIN]
        try:
            gepa = dspy.GEPA(metric=api.metric, reflection_lm=api.proposer_lm(), max_metric_calls=budget,
                             reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=rnd)
            best = gepa.compile(best, trainset=trainset, valset=devset)
        except Exception:
            break
        api.handover(best)
    return best
