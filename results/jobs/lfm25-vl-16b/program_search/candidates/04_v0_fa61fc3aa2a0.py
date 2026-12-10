"""The stage-d single call (stored prompt, standard parser, per-question normalisation), with one or two
labelled pool galaxies (image plus their true vote percentages in the ten-line format) placed before the
question. Sets of examples are built with dspy.LabeledFewShot from pool galaxies, one leaning smooth and one
leaning featured. Each set is scored on a held-out slice of the pool, and each improvement is handed over
until the clock runs low."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single ten-line call with 1-2 labelled pool galaxies as in-context examples, chosen by timed random search over LabeledFewShot sets."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def _closeness(gold, pred, trace=None):
    return 1.0 - api.galaxy_rmse(gold, api.values_of(pred))


def score_of(prog, held):
    ev = dspy.Evaluate(devset=held, metric=_closeness, num_threads=16, display_progress=False,
                       display_table=False, max_errors=100000)
    res = ev(prog)
    return float(getattr(res, "score", res))


def optimise(program):
    api.handover(program)
    pool = api.pool()
    rng = random.Random(0)
    rng.shuffle(pool)
    n_held = min(40, len(pool) // 2)
    held, rest = pool[:n_held], pool[n_held:]

    full = [e for e in rest if all(v is not None for v in e.fractions)]
    if len(full) < 4:
        full = rest
    first = api.question_slice(api.FIRST_QUESTION)

    def leaning(e, smooth):
        f = e.fractions[first]
        if f[0] is None or f[1] is None:
            return False
        return f[0] >= f[1] if smooth else f[1] > f[0]

    smooth_side = [e for e in full if leaning(e, True)] or full
    featured_side = [e for e in full if leaning(e, False)] or full

    start = time.time()
    best_score = score_of(program, held)
    per_eval = time.time() - start
    best = program

    trial = 0
    while api.time_left() > 1.5 * per_eval + 15:
        k = 1 if trial % 3 == 0 else 2
        if k == 1:
            chosen = [rng.choice(full)]
        else:
            chosen = [rng.choice(smooth_side), rng.choice(featured_side)]
            if chosen[0].galaxy_id == chosen[1].galaxy_id:
                chosen = chosen[:1]
        trial += 1
        cand = dspy.LabeledFewShot(k=len(chosen)).compile(program, trainset=chosen)
        t0 = time.time()
        s = score_of(cand, held)
        per_eval = max(per_eval, time.time() - t0)
        if s > best_score:
            best_score, best = s, cand
            api.handover(best)
    api.handover(best)
    return best
