"""One request per galaxy: the image, then a written-out instruction (starting from a hand-written version, not
the stored stage-d prompt, which collapsed to a constant) asking for the ten lines of whole percentages and nothing
else, replies capped at 300 new tokens. Read with api.parse, each question divided by its sum, clipped. The
optimisation step hands over the zero-shot program, then runs dspy.GEPA in timed rounds on the one instruction
(proposer as reflection model, api.metric feedback naming the worst questions), handing over after every round."""

import random
import time

import dspy

from search import program_api as api

IDEA = "One compact ten-line call per galaxy (capped reply), its single instruction rewritten by GEPA in timed rounds; cheap calls buy many GEPA iterations."

MAX_REPLY = 300
N_DEV = 24
N_TRAIN = 300
RESERVE = 40
ROUND_SECONDS = 450

DESCRIBE = {
    "smooth-or-featured": "is the galaxy simply smooth and rounded with no sign of a disk, does it have features "
                          "or a disk, or is the image a star or artifact?",
    "disk-edge-on": "could this be a disk viewed edge-on?",
    "has-spiral-arms": "is there any sign of a spiral arm pattern?",
    "bar": "is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "how prominent is the central bulge, compared with the rest of the galaxy?",
    "how-rounded": "how rounded is it?",
    "bulge-shape": "does the galaxy have a bulge at its centre? If so, what shape?",
    "spiral-winding": "how tightly wound do the spiral arms appear?",
    "spiral-arm-count": "how many spiral arms are there?",
    "something-odd": "is there anything odd about the galaxy?",
}


def instructions():
    meaning = "\n".join(f"- {q}: {DESCRIBE.get(q, q)}" for q in api.QUESTIONS)
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to "
            "ten questions about it:\n" + meaning + "\n"
            "For every question, estimate what percentage of the volunteers who were asked it chose each answer "
            "for this particular galaxy, judging from the image. Volunteers seldom all agree, and small or faint "
            "galaxies split them more evenly: unless the image is very clear, give the less likely answers a real "
            "share too. Answer every line, even for questions that might not be asked. Reply with exactly these "
            "ten lines and nothing else, each N a whole number from 0 to 100, the numbers on each line adding up "
            "to 100:\n" + lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(instructions()), max_tokens=MAX_REPLY)

    def forward(self, image):
        try:
            reply = api.ask(self.predict, image)
        except Exception:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.parse(reply or ""))))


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
