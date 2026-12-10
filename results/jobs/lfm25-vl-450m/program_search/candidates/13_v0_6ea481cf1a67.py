"""Ensemble of single-example calls. Up to five predictors share the stored prompt. Each holds one labeled pool
galaxy (its vote fractions in the ten-line format) as its example. Each one's reply is parsed, divided by its
question sums and clipped. The program's values are the plain mean of the members' replies, again divided by
question sums and clipped. A predictor without an example is unused; if none has one, the first is asked
zero-shot.

The small model largely copies its example's numbers, and one galaxy's numbers are far from most galaxies. The plain
mean of calls anchored on different galaxies is a hedged estimate, and it keeps whatever the replies take from the
image. In the optimisation step each candidate example is run once, greedy, on held-out pool galaxies, and its
replies are cached. Members are then picked by greedy forward selection on the cached replies, so trying a
combination needs no more model calls. The number of members is capped from the measured speed so that scoring
stays well inside its limit. Candidate examples are complete pool galaxies, two of every three taken from those
whose own fractions best fit other pool galaxies.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Plain mean of up to five ten-line calls, each holding a different single labeled pool galaxy as its example; members chosen by greedy forward selection on cached held-out replies."

OUT = next(iter(api.GalaxyVotes.output_fields))
MAX_MEMBERS = 5
SCORING_SECONDS = 650.0


def signature():
    return api.GalaxyVotes.with_instructions(api.stored_prompt() or api.SEED_INSTRUCTIONS)


def read(predictor, image):
    try:
        return api.clip(api.normalise(api.parse(api.ask(predictor, image))))
    except Exception:
        return [api.NO_VALUE] * api.N_VALUES


def combine(replies):
    return api.clip(api.normalise(api.mean(replies)))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        sig = signature()
        self.members = [dspy.Predict(sig) for _ in range(MAX_MEMBERS)]

    def forward(self, image):
        members = [m for m in self.members if m.demos] or self.members[:1]
        lm = api.lm()

        def run(m):
            with dspy.context(lm=lm):
                return read(m, image)

        with ThreadPoolExecutor(max_workers=len(members)) as ex:
            replies = list(ex.map(run, members))
        return api.result(combine(replies))


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


def complete(e):
    return all(v is not None for v in e.fractions)


def fit_as_answer(example, screen):
    """Mean frozen-scorer RMSE of this pool galaxy's own fractions as the answer for other pool galaxies; used only
    to order candidate examples."""
    return sum(api.galaxy_rmse(s, list(example.fractions)) for s in screen) / len(screen)


def ensemble_error(columns, dev):
    errs = []
    for j, e in enumerate(dev):
        errs.append(api.galaxy_rmse(e, combine([c[j] for c in columns])))
    return sum(errs) / len(errs)


def select(cache, dev, kmax):
    chosen, best = [], None
    while len(chosen) < kmax:
        top = None
        for c in cache:
            if c in chosen:
                continue
            s = ensemble_error([cache[x] for x in chosen + [c]], dev)
            if top is None or s < top[0]:
                top = (s, c)
        if top is None:
            break
        if best is not None and top[0] >= best - 1e-4:
            break
        chosen.append(top[1])
        best = top[0]
    return chosen, best


def build(demos):
    prog = Program()
    for m, d in zip(prog.members, demos):
        m.demos = [d]
    return prog


def search(state):
    pool = api.pool()
    rng = random.Random(17)
    rng.shuffle(pool)
    n = len(pool)
    ndev = min(60, max(4, n // 3))
    dev, rest = pool[:ndev], pool[ndev:]
    full = [e for e in rest if complete(e)] or rest
    if not full:
        return
    screen = rest[-150:]
    ranked = sorted(full[:400], key=lambda e: fit_as_answer(e, screen))
    top, others = ranked[:40], ranked[40:]
    rng.shuffle(others)
    order = []
    while top or others:
        order += top[:2]
        top = top[2:]
        order += others[:1]
        others = others[1:]

    cache, demos = {}, {}
    worst_call = None

    def update():
        if not cache or worst_call is None:
            return
        kmax = max(1, min(MAX_MEMBERS, int(SCORING_SECONDS / max(300 * worst_call, 1e-6))))
        chosen, score = select(cache, dev, kmax)
        if chosen and (state["score"] is None or score < state["score"]):
            state["score"] = score
            state["best"] = build([demos[c] for c in chosen])
            api.handover(state["best"])

    for idx, e in enumerate(order):
        est = (worst_call if worst_call is not None else 2.0) * len(dev)
        if api.time_left() < est + 30:
            break
        demo = e.copy(**{OUT: e.answer}).with_inputs("image")
        pred = dspy.Predict(signature())
        pred.demos = [demo]
        t0 = time.time()
        try:
            col = parallel(lambda g: read(pred, g.image), dev)
        except Exception:
            continue
        pc = (time.time() - t0) / len(dev)
        worst_call = pc if worst_call is None else max(worst_call * 0.9, pc)
        missing = sum(1 for vals in col for v in vals if v is None)
        if missing > 0.5 * len(col) * api.N_VALUES:
            continue
        cache[idx] = col
        demos[idx] = demo
        if len(cache) in (1, 2, 4) or len(cache) % 5 == 0:
            update()
    update()


def optimise(program):
    api.handover(program)
    state = {"best": program, "score": None}
    try:
        search(state)
    except Exception:
        pass
    return state["best"]
