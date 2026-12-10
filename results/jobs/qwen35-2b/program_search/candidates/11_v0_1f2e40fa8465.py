"""The single call of the earlier stage (stored prompt, ten-line format, standard parser) with labelled pool
galaxies placed before the question as user/assistant turns, so the model sees real vote-fraction lines. The
earlier attempt at this (BootstrapFewShotWithRandomSearch with max_bootstrapped_demos=0) fails inside DSPy on an
empty random range and silently fell back to zero-shot. Here each candidate example set is made by
dspy.LabeledFewShot from a random draw of 3 or 4 pool galaxies. It is scored with api.metric on 48 held-out pool
galaxies, and the best set so far is handed over each time it improves, for as many sets as the clock allows.
Replies are divided per question by their sum and clipped."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Stored single call plus 3-4 labelled example galaxies; example sets made by dspy.LabeledFewShot and chosen by random search on 48 pool galaxies (fixes the earlier silent zero-shot fallback)."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def as_demo(ex, out_name):
    if out_name != "answer":
        ex = ex.copy(**{out_name: ex.answer})
    return ex.with_inputs("image")


def score_of(result):
    s = getattr(result, "score", result)
    return float(s)


def make_evaluate(valset):
    try:
        return dspy.Evaluate(devset=valset, metric=api.metric, num_threads=16, display_progress=False,
                             max_errors=10 * len(valset) + 10)
    except TypeError:
        return dspy.Evaluate(devset=valset, metric=api.metric, num_threads=16, display_progress=False)


def optimise(program):
    api.handover(program)
    out_name = list(api.GalaxyVotes.output_fields.keys())[0]
    pool = [as_demo(ex, out_name) for ex in api.pool()]
    random.Random(11).shuffle(pool)
    n = len(pool)
    short = api.time_left() < 600 or n < 100
    if short:
        valset, trainset = pool[:6], pool[6:]
    else:
        valset, trainset = pool[:48], pool[48:848]
    if len(trainset) < 4:
        return program
    evaluate = make_evaluate(valset)

    start = time.time()
    try:
        best_score = score_of(evaluate(program))
    except Exception:
        return program
    per_eval = max(5.0, time.time() - start) * 1.3   # examples make requests a little longer
    best = program

    rng = random.Random(5)
    i = 0
    while api.time_left() > per_eval * 1.3 + 20.0:
        k = 3 + (i % 2)
        subset = rng.sample(trainset, k)
        i += 1
        try:
            cand = dspy.LabeledFewShot(k=k).compile(program, trainset=subset, sample=False)
        except Exception:
            continue
        t0 = time.time()
        try:
            s = score_of(evaluate(cand))
        except Exception:
            s = None
        per_eval = max(per_eval, time.time() - t0)
        if s is not None and s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
