"""The single call of the earlier stage (stored prompt, ten-line format, standard parser), with its instruction
rewritten by GEPA. The proposer reflects on the metric's feedback (the worst questions, the unread values) on
pool minibatches. The number of metric calls is sized to the clock from a timed first evaluation, so that GEPA
finishes and hands over before the limit. Replies are divided per question by their sum and clipped."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single stored-prompt call (one call per galaxy) whose instruction GEPA rewrites from the metric's per-question feedback, budget sized to the clock."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(2).shuffle(pool)
    n = len(pool)
    short = api.time_left() < 600 or n < 100
    if short:
        valset, trainset = pool[:6], pool[6:]
    else:
        valset, trainset = pool[:24], pool[24:424]
    try:
        start = time.time()
        dspy.Evaluate(devset=valset, metric=api.metric, num_threads=16, display_progress=False)(program)
        lat = max(2.0, time.time() - start)
        per_iter = 3.0 * lat + 40.0
        budget = api.time_left() * 0.6 - lat
        iters = int(budget / per_iter)
        if iters < 1:
            return program
        mb = 4
        calls = len(valset) + iters * 2 * mb + (iters // 2 + 1) * len(valset)
        gepa = dspy.GEPA(metric=api.metric, reflection_lm=api.proposer_lm(), max_metric_calls=calls,
                         reflection_minibatch_size=mb, num_threads=16, track_stats=False, seed=0)
        best = gepa.compile(program, trainset=trainset, valset=valset)
    except Exception:
        return program
    api.handover(best)
    return best
