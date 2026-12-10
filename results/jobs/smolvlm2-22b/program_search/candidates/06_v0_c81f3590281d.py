"""The stage-d single call (the stored optimised prompt, the ten-line reply, the standard parser), with one example
in the request. The example is a pool galaxy, its image followed by its volunteers' percentages in the ten-line
format, placed before the question. dspy.LabeledFewShot (k=1) draws candidate examples from complete pool
galaxies, meaning those where all ten questions were asked, so the example shows every line. Each draw is scored
with api.metric on the same held-out pool galaxies. The best program is handed over whenever it improves,
starting from the one with no example.

Why: alone, the model writes the same round numbers for every galaxy. A real example of how volunteers split
their votes, shown next to its image, gives it a template of realistic fractions. It also gives a second image
to compare against."""

import random

import dspy

from search import program_api as api

IDEA = ("Stage-d ten-line call plus one labelled example galaxy (image + true percentages) chosen by repeated "
        "dspy.LabeledFewShot draws scored on held-out pool galaxies; handover on every improvement.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def number_metric(gold, pred, trace=None):
    m = api.metric(gold, pred, trace)
    s = getattr(m, "score", None)
    return float(m) if s is None else float(s)


def score_of(result):
    s = getattr(result, "score", result)
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("-inf")


def complete(example):
    fr = getattr(example, "fractions", None)
    return isinstance(fr, (list, tuple)) and all(v is not None for v in fr)


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(11).shuffle(pool)
    n_held = min(16, max(4, len(pool) // 2))
    held, rest = pool[:n_held], pool[n_held:]
    candidates = [ex for ex in rest if complete(ex)] or rest
    if not candidates:
        return program
    evaluate = dspy.Evaluate(devset=held, metric=number_metric, num_threads=16, display_progress=False)
    best, best_score = program, score_of(evaluate(program))
    rng = random.Random(23)
    tried = set()
    while api.time_left() > 150:
        fresh = [ex for ex in candidates if ex.galaxy_id not in tried]
        if not fresh:
            break
        draw = rng.sample(fresh, min(5, len(fresh)))
        cand = dspy.LabeledFewShot(k=1).compile(program, trainset=draw, sample=True)
        for p in cand.predictors():
            for d in p.demos:
                tried.add(getattr(d, "galaxy_id", None))
        tried.update(ex.galaxy_id for ex in draw[:1])
        try:
            s = score_of(evaluate(cand))
        except Exception:
            continue
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
