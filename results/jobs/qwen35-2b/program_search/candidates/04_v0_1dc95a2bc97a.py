"""The single call of the earlier stage (stored prompt, ten-line format, standard parser), now with labelled pool
galaxies placed before the question as user/assistant turns so the model sees what real vote fractions look like.
The example sets are chosen by dspy.BootstrapFewShotWithRandomSearch (labelled demos only) on a pool subset,
with the number of candidate sets sized to the clock. Replies are divided per question by their sum and clipped."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Stored single-call prompt plus labelled example galaxies (multi-image few-shot), example sets chosen by random search on the pool."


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


def optimise(program):
    api.handover(program)
    out_name = list(api.GalaxyVotes.output_fields.keys())[0]
    pool = [as_demo(ex, out_name) for ex in api.pool()]
    random.Random(1).shuffle(pool)
    n = len(pool)
    short = api.time_left() < 600 or n < 100
    if short:
        n_val = max(4, n // 2)
        valset, trainset = pool[:n_val], pool[n_val:]
    else:
        valset, trainset = pool[:32], pool[32:332]

    try:
        start = time.time()
        dspy.Evaluate(devset=valset, metric=api.metric, num_threads=16, display_progress=False)(program)
        per_eval = max(5.0, time.time() - start) * 1.6  # demos make requests longer
        budget = api.time_left() * 0.7
        n_cand = int(budget / per_eval) - 3
        if n_cand < 1:
            return program
        n_cand = min(n_cand, 12)
        opt = dspy.BootstrapFewShotWithRandomSearch(metric=api.metric, max_bootstrapped_demos=0,
                                                    max_labeled_demos=3, num_candidate_programs=n_cand,
                                                    num_threads=16)
        best = opt.compile(program, trainset=trainset, valset=valset)
    except Exception:
        return program
    api.handover(best)
    return best
