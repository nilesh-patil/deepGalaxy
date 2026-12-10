"""Describe, then estimate. First call: the image and a request for a one-sentence description of its shape and
structure (greedy, so it is the same for a galaxy every time). Second call: the image, the stored prompt and the
description as a further input field; the reply is read by the standard parser, divided by its question sums and
clipped.

Examples for the second call are pool galaxies with their own first-call descriptions and their vote fractions
in the ten-line format. They are chosen by random search on two held-out sets of pool galaxies. Descriptions are
computed once and cached, so each search step only re-runs the second call.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Two calls: the model first describes the galaxy in one sentence, then estimates the ten-line votes from image plus description, with described pool examples chosen by random search."

OUT = next(iter(api.GalaxyVotes.output_fields))

DESCRIBE = ("This is an image of a galaxy from the Sloan Digital Sky Survey. In one short sentence, describe only "
            "what you actually see at the centre of the image: its overall shape (round, oval, elongated, a thin "
            "streak), whether it looks smooth or shows structure such as spiral arms, a bar, a bright central "
            "bulge or a ring, and whether there are other objects or anything unusual.")


def estimate_instructions():
    base = api.stored_prompt() or api.SEED_INSTRUCTIONS
    return ("A short description of this galaxy image, written by an observer, is given after these instructions "
            "as 'description'. Use both the image and the description.\n\n" + base)


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.describe = dspy.Predict(api.GalaxyVotes.with_instructions(DESCRIBE))
        sig = api.GalaxyVotes.with_instructions(estimate_instructions()).append(
            "description", dspy.InputField(desc="a short description of the galaxy image"), type_=str)
        self.estimate = dspy.Predict(sig)

    def description(self, image):
        text = api.ask(self.describe, image)
        return " ".join(str(text).split())[:300]

    def votes(self, image, description):
        return api.clip(api.normalise(api.parse(api.ask(self.estimate, image, description=description))))

    def forward(self, image):
        return api.result(self.votes(image, self.description(image)))


def optimise(program):
    api.handover(program)
    best = program
    pool = api.pool()
    rng = random.Random(2)
    rng.shuffle(pool)
    n = len(pool)
    ndev = min(16, max(2, n // 4))
    dev1, dev2 = pool[:ndev], pool[ndev:2 * ndev]
    rest = pool[2 * ndev:2 * ndev + 48]
    if not rest:
        return best
    try:
        pairs = parallel(lambda e: (e.galaxy_id, program.description(e.image)), dev1 + dev2 + rest)
    except Exception:
        return best
    descs = dict(pairs)
    demos = [e.copy(description=descs[e.galaxy_id], **{OUT: e.answer}).with_inputs("image", "description")
             for e in rest]

    def score(prog, dev):
        errs = parallel(lambda e: api.galaxy_rmse(e, prog.votes(e.image, descs[e.galaxy_id])), dev)
        return sum(errs) / len(errs)

    t0 = time.time()
    try:
        best1 = score(best, dev1)
        best2 = score(best, dev2)
    except Exception:
        return best
    cost = (time.time() - t0) / 2

    i = 0
    while True:
        k = 1 + i % 3
        i += 1
        if api.time_left() < cost * (1 + k) * 3 + 20:
            break
        cand = Program()
        cand.estimate.demos = rng.sample(demos, min(k, len(demos)))
        try:
            s1 = score(cand, dev1)
            if s1 >= best1:
                continue
            if api.time_left() < cost * (1 + k) * 1.5 + 10:
                break
            s2 = score(cand, dev2)
        except Exception:
            continue
        if s1 + s2 < best1 + best2:
            best, best1, best2 = cand, s1, s2
            api.handover(best)
    return best
