"""Single call per galaxy with contrasting labeled examples (anchors) placed before the question.

Earlier single-call programs gave the same reply for every galaxy. Here the examples are chosen to differ: one pool
galaxy that volunteers mostly called smooth, one they mostly called featured (both moderately, so the copied numbers
stay hedged), and sometimes an edge-on disk. The instruction asks the model to compare the galaxy with the
examples and give numbers like the one it most resembles, or in between. Which anchors are used (and their order)
is chosen by random search on two held-out sets of pool galaxies.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Single call with contrasting labeled anchors (a smooth, a featured, sometimes an edge-on pool galaxy) and an instruction to compare, anchors chosen by random search."

OUT = next(iter(api.GalaxyVotes.output_fields))

GUIDE = ("Before this galaxy you were shown example galaxies, each with the votes Galaxy Zoo volunteers actually "
         "gave it. The examples differ: some look smooth, some show a disk or structure. Compare this galaxy with "
         "them. If it looks like one of the examples, give numbers close to that example's numbers; if it lies "
         "between them, give numbers between theirs. Do not simply repeat the last example.\n\n")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(GUIDE + prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


def mean_rmse(program, devset):
    errs = parallel(lambda e: api.galaxy_rmse(e, api.values_of(program(image=e.image))), devset)
    return sum(errs) / len(errs)


def stratum(items, index, sl, low, high):
    """Pool galaxies whose answer `index` of a question lies in [low, high]; the strongest few if none do."""
    known = [e for e in items if e.fractions[sl][0] is not None]
    band = [e for e in known if low <= e.fractions[sl][index] <= high]
    if band:
        return band
    return sorted(known, key=lambda e: -e.fractions[sl][index])[:3]


def search(program):
    best = program
    pool = api.pool()
    rng = random.Random(7)
    rng.shuffle(pool)
    n = len(pool)
    ndev = min(32, max(2, n // 4))
    dev1, dev2, rest = pool[:ndev], pool[ndev:2 * ndev], pool[2 * ndev:]
    if not rest:
        return best
    complete = [e for e in rest if all(v is not None for v in e.fractions)] or rest
    first = api.question_slice(api.FIRST_QUESTION)
    edge = api.question_slice("disk-edge-on")
    smooth = stratum(complete, 0, first, 0.55, 0.85)
    featured = stratum(complete, 1, first, 0.55, 0.85)
    edge_on = stratum(complete, 0, edge, 0.5, 0.9)

    def demo(e):
        return e.copy(**{OUT: e.answer}).with_inputs("image")

    t0 = time.time()
    best1 = mean_rmse(best, dev1)
    best2 = mean_rmse(best, dev2)
    cost = max((time.time() - t0) / 2, 1.0)

    i = 0
    while i < 10000:
        i += 1
        if not smooth or not featured:
            break
        chosen = [rng.choice(smooth), rng.choice(featured)]
        if edge_on and rng.random() < 0.35:
            chosen.append(rng.choice(edge_on))
        rng.shuffle(chosen)
        if len({e.galaxy_id for e in chosen}) < len(chosen):
            continue
        k = len(chosen)
        if api.time_left() < cost * (1 + k) * 3 + 20:
            break
        cand = Program()
        cand.predict.demos = [demo(e) for e in chosen]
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


def optimise(program):
    api.handover(program)
    try:
        return search(program)
    except Exception:
        return None
