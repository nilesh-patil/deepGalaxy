"""The stored single call with one labelled pool galaxy placed before the question.

One example lowered the answer-only call's error a little (80d8035d1b27), but that call started from a weaker
instruction than the stored prompt. Here the stored prompt is kept, and one pool galaxy is placed before the
question: its image, then its true vote fractions in the pool's ten-line form. The example shows the model how
split real votes are and which questions go unasked. Only one example is placed, because two with the stored
prompt ran past the scoring clock.

The optimisation step hands over the stored program first. It then draws example galaxies with many votes,
alternating between mostly-smooth, mostly-featured and mixed ones. Each is placed with dspy.LabeledFewShot and
scored with dspy.Evaluate and api.metric on held-out pool galaxies. A try is handed over only if it beats the
best so far and its latency stays close to the stored call's.
"""

import random
import time

import dspy

from search import program_api as api

IDEA = "Stored prompt + 1 labelled pool galaxy (true ten-line split) as example; LabeledFewShot random search over smooth/featured/mixed galaxies, latency relative to the stored call."

OUT = next(iter(api.GalaxyVotes.output_fields))
SF = api.question_slice("smooth-or-featured")
MIN_VOTES = 20


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        try:
            text = api.ask(self.predict, image)
        except Exception:
            text = ""
        return api.result(api.clip(api.normalise(api.parse(text or ""))))


def as_demo(ex):
    return dspy.Example(image=ex.image, galaxy_id=ex.galaxy_id, **{OUT: ex.answer}).with_inputs("image")


def score_of(res):
    s = getattr(res, "score", res)
    try:
        return float(s)
    except Exception:
        return float("-inf")


def timed(evaluate, prog):
    start = time.time()
    s = score_of(evaluate(prog))
    return s, time.time() - start


def groups(rest):
    smooth, featured, mixed = [], [], []
    for ex in rest:
        if not getattr(ex, "answer", None):
            continue
        f = ex.fractions[SF]
        if f[0] is None or f[1] is None:
            continue
        votes = getattr(ex, "votes", None) or {}
        if (votes.get("smooth-or-featured") or 0) < MIN_VOTES:
            continue
        if f[0] >= 0.65:
            smooth.append(ex)
        elif f[1] >= 0.65:
            featured.append(ex)
        else:
            mixed.append(ex)
    return [g for g in (smooth, featured, mixed) if g]


def optimise(program):
    api.handover(program)
    pool = api.pool()
    rng = random.Random(0)
    rng.shuffle(pool)
    n_dev = min(32, max(4, len(pool) // 2))
    devset = [ex.with_inputs("image") for ex in pool[:n_dev]]
    sets = groups(pool[n_dev:])
    if not sets:
        sets = [[ex for ex in pool[n_dev:] if getattr(ex, "answer", None)]]
        if not sets[0]:
            return program
    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    try:
        best_score, base_took = timed(evaluate, program)
    except Exception:
        return program
    base_took = max(1.0, base_took)
    best, last, tries = program, base_took, 0
    while tries < 14 and api.time_left() > 1.4 * last + 30:
        g = sets[tries % len(sets)]
        tries += 1
        try:
            cand = dspy.LabeledFewShot(k=1).compile(Program(), trainset=[as_demo(rng.choice(g))])
            s, took = timed(evaluate, cand)
        except Exception:
            continue
        last = max(last, took)
        if took > 1.1 * base_took + 15:
            continue
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
