"""Ensemble of single-example ten-line calls, with a measured scoring-time budget.

Up to three predictors share the stored prompt. The first member is always asked: zero-shot, or holding one labeled
pool galaxy. Each further member is asked only when it holds one labeled pool galaxy. Each reply is parsed, divided
by its question sums and clipped. The program's values are the plain mean of the members' replies, again divided by
question sums and clipped.

The small model largely copies its example's numbers, so one call is pinned to one galaxy's votes. The plain mean of
calls anchored on different galaxies gives a hedged estimate and keeps whatever the replies take from the image.

In the optimisation step, each candidate (zero-shot, then single labeled galaxies) is run once on held-out pool
galaxies. Its replies and per-call latencies are cached. Members are picked by greedy forward selection on the
cached replies. A set is allowed only if its projected scoring time stays inside a budget. That projection uses the
latencies, scaled by a sequential timing of the zero-shot call. Before the step ends, the chosen program is timed
sequentially on a few galaxies. Members are dropped while that projection is over the limit. The earlier five-member
ensemble failed for lack of such a guard.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Plain mean of up to three ten-line calls, each anchored on its own labeled pool galaxy (or zero-shot), chosen by greedy forward selection on cached held-out replies under a measured scoring-time budget."

OUT = next(iter(api.GalaxyVotes.output_fields))
MAX_MEMBERS = 3
BUDGET = 550.0
HARD_LIMIT = 800.0
ZERO = "zero"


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

    def used(self):
        return self.members[:1] + [m for m in self.members[1:] if m.demos]

    def forward(self, image):
        members = self.used()
        if len(members) == 1:
            return api.result(combine([read(members[0], image)]))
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


def timed_read(predictor, image):
    t0 = time.time()
    vals = read(predictor, image)
    return vals, time.time() - t0


def complete(e):
    return all(v is not None for v in e.fractions)


def fit_as_answer(example, screen):
    """Mean frozen-scorer RMSE of this pool galaxy's own fractions as the answer for other pool galaxies; used only
    to order candidate examples."""
    return sum(api.galaxy_rmse(s, list(example.fractions)) for s in screen) / max(len(screen), 1)


def seq_projection(program, galaxies):
    """Seconds to score 300 galaxies one after another, projected from a sequential run on a few pool galaxies."""
    t0 = time.time()
    for e in galaxies:
        program(image=e.image)
    return 300.0 * (time.time() - t0) / max(len(galaxies), 1)


def ensemble_error(columns, dev):
    errs = [api.galaxy_rmse(e, combine([c[j] for c in columns])) for j, e in enumerate(dev)]
    return sum(errs) / len(errs)


def projected(lat, keys, ratio):
    n = len(lat[keys[0]])
    per = sum(max(lat[k][j] for k in keys) for j in range(n)) / n
    return 300.0 * ratio * per * (1.0 + 0.2 * (len(keys) - 1))


def select(cache, lat, dev, ratio):
    chosen, best = [], None
    while len(chosen) < MAX_MEMBERS:
        top = None
        for c in cache:
            if c in chosen:
                continue
            trial = chosen + [c]
            if c == ZERO and chosen:
                continue
            if len(trial) > 1 and projected(lat, trial, ratio) > BUDGET:
                continue
            s = ensemble_error([cache[x] for x in trial], dev)
            if top is None or s < top[0]:
                top = (s, c)
        if top is None:
            break
        if best is not None and top[0] >= best - 1e-3:
            break
        chosen.append(top[1])
        best = top[0]
    return chosen, best


def build(keys, demos):
    prog = Program()
    rest = [k for k in keys if k != ZERO]
    slots = prog.members[1:] if ZERO in keys else prog.members
    for m, k in zip(slots, rest):
        m.demos = [demos[k]]
    return prog


def update(state, cache, lat, demos, dev, ratio):
    if not cache:
        return
    chosen, score = select(cache, lat, dev, ratio)
    if chosen and (state["score"] is None or score < state["score"] - 1e-4):
        state["score"] = score
        state["keys"] = chosen
        state["best"] = build(chosen, demos)
        api.handover(state["best"])


def finalise(state, demos, check):
    keys = list(state.get("keys") or [])
    while len(keys) > 1 and api.time_left() > 45:
        try:
            proj = seq_projection(build(keys, demos), check)
        except Exception:
            break
        if proj <= HARD_LIMIT:
            break
        keys = keys[:-1]
        state["keys"] = keys
        state["best"] = build(keys, demos)
        api.handover(state["best"])


def search(state):
    pool = api.pool()
    rng = random.Random(41)
    rng.shuffle(pool)
    n = len(pool)
    ndev = min(64, max(4, n // 3))
    dev, rest = pool[:ndev], pool[ndev:]
    if not rest:
        return
    check = rest[:8]
    full = [e for e in rest if complete(e)] or rest
    screen = rest[-150:]
    ranked = sorted(full[:300], key=lambda e: fit_as_answer(e, screen))
    top, others = ranked[:30], ranked[30:]
    rng.shuffle(others)
    order = []
    while top or others:
        order += top[:2]
        top = top[2:]
        order += others[:1]
        others = others[1:]

    ratio = 1.0
    try:
        p0 = seq_projection(Program(), check[:4])
    except Exception:
        p0 = None

    cache, lat, demos = {}, {}, {}
    entries = [(ZERO, None)] + list(enumerate(order))
    est = None
    count = 0
    for key, e in entries:
        need = (est if est is not None else 30.0) + 120.0
        if api.time_left() < need:
            break
        pred = dspy.Predict(signature())
        demo = None
        if e is not None:
            demo = e.copy(**{OUT: e.answer}).with_inputs("image")
            pred.demos = [demo]
        t0 = time.time()
        try:
            res = parallel(lambda g: timed_read(pred, g.image), dev)
        except Exception:
            continue
        spent = time.time() - t0
        est = spent if est is None else max(0.8 * est, spent)
        col = [v for v, _ in res]
        ls = [t for _, t in res]
        if key == ZERO and p0 is not None:
            c0 = sum(ls) / max(len(ls), 1)
            ratio = min(1.0, max(0.05, (p0 / 300.0) / max(c0, 1e-6)))
        missing = sum(1 for vals in col for v in vals if v is None)
        if key != ZERO and missing > 0.3 * len(col) * api.N_VALUES:
            continue
        cache[key] = col
        lat[key] = ls
        if demo is not None:
            demos[key] = demo
        count += 1
        if count <= 3 or count % 4 == 0:
            update(state, cache, lat, demos, dev, ratio)
    update(state, cache, lat, demos, dev, ratio)
    finalise(state, demos, check)


def optimise(program):
    api.handover(program)
    state = {"best": program, "score": None, "keys": None}
    try:
        search(state)
    except Exception:
        pass
    return state["best"]
