"""One call per galaxy in the ten-line format, with an explicit instruction that lists every line to fill in.
The predictor holds one example: a pool galaxy whose ten questions were all asked, with its vote fractions
written out as whole percentages in the full ten-line format. dspy.LabeledFewShot(k=1) proposes a different pool
galaxy each round from a fresh shuffle. Each proposal is scored with api.metric on a held-out pool slice and kept
if it beats the best so far and the projected scoring time stays safe. The best program is handed over after
every improvement. Replies are read with the standard parser, then each question is divided by its sum and the
values are clipped."""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Explicit ten-line single call plus one fully labelled pool galaxy as example, chosen by a long "
        "LabeledFewShot(k=1) search scored on a pool slice; per-question normalised.")

OUT = list(api.GalaxyVotes.output_fields.keys())[0]
FORMAT = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
INSTRUCTIONS = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered "
                "ten questions about its shape. For each question, estimate what percentage of volunteers chose "
                "each answer. Reply with exactly the ten lines below and nothing else, in this order, replacing "
                "every N with a whole number from 0 to 100; the numbers on each line add up to 100.\n" + FORMAT)
MAX_PROJECTED_S = 1000.0


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        try:
            vals = api.parse(api.ask(self.predict, image))
        except Exception:
            vals = [api.NO_VALUE] * api.N_VALUES
        return api.result(api.clip(api.normalise(vals)))


def complete(ex):
    return bool(ex.get("answer")) and all(v is not None for v in list(ex.fractions))


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def optimise(program):
    pool = api.pool()
    random.Random(0).shuffle(pool)
    n_dev = min(20, max(4, len(pool) // 3))
    devset = [ex.with_inputs("image") for ex in pool[:n_dev]]
    rest = pool[n_dev:]
    chosen = [ex for ex in rest if complete(ex)] or [ex for ex in rest if ex.get("answer")]
    demos = [ex.copy(**{OUT: ex.answer}).with_inputs("image") for ex in chosen]
    waves_dev = max(math.ceil(len(devset) / 16), 1)
    waves_full = math.ceil(300 / 16)

    best = program
    t0 = time.time()
    try:
        best_score = score(program, devset)
    except Exception:
        best_score = float("-inf")
    round_time = max(time.time() - t0, 1.0)
    api.handover(best)

    r = 0
    while demos and api.time_left() > 1.5 * round_time + 20:
        r += 1
        sample = list(demos)
        random.Random(r).shuffle(sample)
        t1 = time.time()
        try:
            cand = dspy.LabeledFewShot(k=1).compile(program.deepcopy(), trainset=sample[:1])
            s = score(cand, devset)
        except Exception:
            continue
        took = max(time.time() - t1, 1.0)
        round_time = max(round_time, took)
        projected = took * waves_full / waves_dev
        if s > best_score and projected < MAX_PROJECTED_S:
            best, best_score = cand, s
            api.handover(best)
    api.handover(best)
    return best
