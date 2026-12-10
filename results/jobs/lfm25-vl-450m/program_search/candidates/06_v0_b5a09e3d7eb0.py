"""Single request per galaxy with the stored prompt, read as the plain mean of five sampled replies (seeds set by
the harness). Each reply is parsed with the standard parser and divided by its question sums before averaging.

Greedy decoding gave the same reply for every galaxy. Sampling spreads the replies, and their mean is a hedged
estimate that can still move with the image. Labeled pool galaxies are placed before the question as examples;
they are chosen by random search, evaluated with the same sampled reading, and kept only when they beat the
current choice on two held-out sets of pool galaxies.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Stored-prompt single call read as the plain mean of 5 sampled replies (temperature 1.0), with 0-2 labeled pool examples chosen by random search under that same sampled reading."

N_SAMPLES = 5
TEMPERATURE = 1.0
OUT = next(iter(api.GalaxyVotes.output_fields))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, n=N_SAMPLES, temperature=TEMPERATURE)
        vals = api.mean([api.normalise(api.parse(r)) for r in replies])
        return api.result(api.clip(api.normalise(vals)))


def mean_rmse(program, devset):
    lm = api.lm()

    def run(e):
        with dspy.context(lm=lm):
            return api.galaxy_rmse(e, api.values_of(program(image=e.image)))

    with ThreadPoolExecutor(max_workers=16) as ex:
        errs = list(ex.map(run, devset))
    return sum(errs) / len(errs)


def optimise(program):
    api.handover(program)
    best = program
    pool = api.pool()
    rng = random.Random(1)
    rng.shuffle(pool)
    n = len(pool)
    ndev = min(16, max(2, n // 4))
    dev1, dev2, rest = pool[:ndev], pool[ndev:2 * ndev], pool[2 * ndev:]
    if not rest:
        return best
    demos = [e.copy(**{OUT: e.answer}).with_inputs("image") for e in rest]

    t0 = time.time()
    try:
        best1 = mean_rmse(best, dev1)
        best2 = mean_rmse(best, dev2)
    except Exception:
        return best
    cost = (time.time() - t0) / 2

    i = 0
    while True:
        k = 1 + i % 2
        i += 1
        if api.time_left() < cost * (1 + k) * 3 + 20:
            break
        chosen = rng.sample(demos, min(k, len(demos)))
        cand = Program()
        cand.predict.demos = chosen
        try:
            s1 = mean_rmse(cand, dev1)
            if s1 >= best1:
                continue
            if api.time_left() < cost * (1 + k) * 1.5 + 10:
                break
            s2 = mean_rmse(cand, dev2)
        except Exception:
            continue
        if s1 + s2 < best1 + best2:
            best, best1, best2 = cand, s1, s2
            api.handover(best)
    return best
