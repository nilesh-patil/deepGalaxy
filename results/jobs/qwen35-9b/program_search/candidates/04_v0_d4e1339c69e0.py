"""The single call of the earlier stage with labelled pool galaxies as examples before the question.

Each example is a pool galaxy's image followed by its true vote fractions, written as the pool's ten-line
answer. The examples show the model the scale of real vote fractions and which questions go unasked. Each try
takes one mostly-smooth and one mostly-featured galaxy from the pool and fills the predictor through
dspy.LabeledFewShot. Every try is scored with dspy.Evaluate and api.metric on held-out pool galaxies, and the
best program so far is handed over after each try. The search stops before the clock runs out.
"""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single ten-line call + 2 labelled pool galaxies (true fractions) as examples, picked by LabeledFewShot random search on api.metric."

OUT = next(iter(api.GalaxyVotes.output_fields))
SF = api.question_slice("smooth-or-featured")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.parse(api.ask(self.predict, image))))


def as_demo(ex):
    return dspy.Example(image=ex.image, galaxy_id=ex.galaxy_id, **{OUT: ex.answer}).with_inputs("image")


def score_of(res):
    s = getattr(res, "score", res)
    try:
        return float(s)
    except Exception:
        return float("-inf")


def optimise(program):
    api.handover(program)
    pool = api.pool()
    rng = random.Random(0)
    rng.shuffle(pool)
    n_dev = min(32, max(4, len(pool) // 2))
    devset = [ex.with_inputs("image") for ex in pool[:n_dev]]
    rest = pool[n_dev:]
    smooth, featured = [], []
    for ex in rest:
        f = ex.fractions[SF]
        if f[0] is None or f[1] is None:
            continue
        (smooth if f[0] >= f[1] else featured).append(ex)
    if not smooth or not featured:
        return program

    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    start = time.time()
    best, best_score = program, score_of(evaluate(program))
    last = time.time() - start
    tries = 0
    while tries < 15 and api.time_left() > 2.0 * last + 30:
        tries += 1
        picks = [rng.choice(smooth), rng.choice(featured)]
        try:
            cand = dspy.LabeledFewShot(k=2).compile(Program(), trainset=[as_demo(e) for e in picks])
            start = time.time()
            s = score_of(evaluate(cand))
            last = max(last, time.time() - start)
        except Exception:
            continue
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
