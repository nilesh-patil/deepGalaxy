"""Single request per galaxy with the stored prompt, read as the plain mean of three sampled replies (seeds set by
the harness). Each reply is parsed, divided by its question sums and clipped, and then the replies are averaged.

Greedy decoding gave the mode, the same for every galaxy. The mean of a few samples shows how sure the model is,
so it can move with the image. The earlier sampled program timed out with five samples at temperature 1.0. This
one uses three samples at 0.7. A candidate whose measured speed projects a scoring time above the limit's margin
is never accepted. Examples are labeled pool galaxies: complete ones whose own fractions best fit other pool
galaxies, then random ones. They are chosen by random search under the sampled reading, kept only when they beat
the current choice on two held-out sets of pool galaxies.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Stored-prompt single call read as the plain mean of 3 sampled replies (temperature 0.7), with 1-2 labeled examples chosen by random search under the sampled reading and a scoring-time guard."

N_SAMPLES = 3
TEMPERATURE = 0.7
SCORING_SECONDS = 850.0
OUT = next(iter(api.GalaxyVotes.output_fields))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, n=N_SAMPLES, temperature=TEMPERATURE)
        vals = api.mean([api.clip(api.normalise(api.parse(r))) for r in replies])
        return api.result(api.clip(api.normalise(vals)))


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


def timed_rmse(program, devset):
    t0 = time.time()
    errs = parallel(lambda e: api.galaxy_rmse(e, api.values_of(program(image=e.image))), devset)
    per_galaxy = (time.time() - t0) / len(devset)
    return sum(errs) / len(errs), per_galaxy


def complete(e):
    return all(v is not None for v in e.fractions)


def fit_as_answer(example, screen):
    """Mean frozen-scorer RMSE of this pool galaxy's own fractions as the answer for other pool galaxies; used only
    to order candidate examples."""
    return sum(api.galaxy_rmse(s, list(example.fractions)) for s in screen) / len(screen)


def search(state):
    pool = api.pool()
    rng = random.Random(29)
    rng.shuffle(pool)
    n = len(pool)
    ndev = min(16, max(2, n // 4))
    dev1, dev2, rest = pool[:ndev], pool[ndev:2 * ndev], pool[2 * ndev:]
    if not rest:
        return
    full = [e for e in rest if complete(e)] or rest
    screen = rest[-150:]
    ranked = sorted(full[:400], key=lambda e: fit_as_answer(e, screen))
    demos = [e.copy(**{OUT: e.answer}).with_inputs("image") for e in ranked[:30]]
    if not demos:
        return

    t0 = time.time()
    best1, pg1 = timed_rmse(state["best"], dev1)
    best2, pg2 = timed_rmse(state["best"], dev2)
    cost = max((time.time() - t0) / 2, 1.0)

    i = 0
    while i < 10000:
        if i < 6:
            chosen = [demos[i]] if i < len(demos) else []
        else:
            k = 1 + (i % 2)
            source = demos[:10] if rng.random() < 0.5 else demos
            chosen = rng.sample(source, min(k, len(source)))
        i += 1
        if not chosen:
            continue
        k = len(chosen)
        if api.time_left() < cost * (1 + k) * 3 + 20:
            break
        cand = Program()
        cand.predict.demos = list(chosen)
        try:
            s1, p1 = timed_rmse(cand, dev1)
            if s1 >= best1 or 300 * p1 > SCORING_SECONDS:
                continue
            if api.time_left() < cost * (1 + k) * 1.5 + 10:
                break
            s2, p2 = timed_rmse(cand, dev2)
        except Exception:
            continue
        if 300 * max(p1, p2) > SCORING_SECONDS:
            continue
        if s1 + s2 < best1 + best2:
            best1, best2 = s1, s2
            state["best"] = cand
            api.handover(cand)


def optimise(program):
    api.handover(program)
    state = {"best": program}
    try:
        search(state)
    except Exception:
        pass
    return state["best"]
