"""Single call per galaxy (the stored prompt), plus labeled example galaxies placed before the question.

The examples are pool galaxies with their vote fractions written out in the ten-line format. They are chosen by
dspy.LabeledFewShot over random draws of the pool. A draw is kept only if it beats the current best on a first
held-out set of pool galaxies and then also on the two held-out sets together. If the processor refuses
several images, every draw fails and the zero-shot program stays the candidate.
"""

import random
import time

import dspy

from search import program_api as api

IDEA = "Stored-prompt single call plus 1-3 labeled pool galaxies as in-request examples, chosen by LabeledFewShot random search on held-out pool galaxies."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def evaluate(program, devset):
    ev = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    r = ev(program)
    return float(getattr(r, "score", r))


def optimise(program):
    api.handover(program)
    best = program
    pool = api.pool()
    rng = random.Random(0)
    rng.shuffle(pool)
    n = len(pool)
    ndev = min(32, max(3, n // 3))
    dev1, dev2, rest = pool[:ndev], pool[ndev:2 * ndev], pool[2 * ndev:]
    if not rest:
        return best
    out = next(iter(api.GalaxyVotes.output_fields))
    demos = [e.copy(**{out: e.answer}).with_inputs("image") for e in rest]

    t0 = time.time()
    try:
        best1 = evaluate(best, dev1)
        best2 = evaluate(best, dev2)
    except Exception:
        return best
    base_cost = (time.time() - t0) / 2

    i = 0
    while True:
        k = 1 + i % 3
        est = base_cost * (1 + k) * 2.5 + 10
        if api.time_left() < est + 15:
            break
        chosen = rng.sample(demos, min(k, len(demos)))
        cand = dspy.LabeledFewShot(k=len(chosen)).compile(Program(), trainset=chosen)
        i += 1
        try:
            s1 = evaluate(cand, dev1)
        except Exception:
            continue
        if s1 <= best1:
            continue
        if api.time_left() < base_cost * (1 + k) * 1.5 + 10:
            break
        try:
            s2 = evaluate(cand, dev2)
        except Exception:
            continue
        if s1 + s2 > best1 + best2:
            best, best1, best2 = cand, s1, s2
            api.handover(best)
    return best
