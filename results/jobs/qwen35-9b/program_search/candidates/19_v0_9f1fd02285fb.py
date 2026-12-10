"""The stored prompt's instruction rewritten by dspy.COPRO, checked on separate pool galaxies.

GEPA on the stored prompt handed over nothing, because its evaluations of the long-reply call filled the clock.
COPRO on an answer-only prompt ran within the clock but started from a weaker instruction. Here COPRO starts
from the stored prompt. The step works in this order:
1. Hand over the stored program, then time it on held-out pool galaxies.
2. Size COPRO's depth (one or two rounds of four instructions) from that latency.
3. Run COPRO with api.proposer_lm() proposing and api.metric judging, on a separate fit set of pool galaxies.
4. Hand COPRO's program over only if it scores at least as well as the stored prompt on the held-out galaxies
   and its latency stays close to the stored call's.
Replies are read by the standard parser, then each question is divided by its sum and clipped.
"""

import random
import time

import dspy

from search import program_api as api

IDEA = "COPRO (breadth 4, depth 1-2 sized to the clock) rewrites the stored prompt; kept only if it beats the stored prompt on held-out pool galaxies at similar latency."

BREADTH = 4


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


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(32, max(2, len(pool) // 2))
    devset = pool[:n_dev]
    fitset = pool[n_dev:n_dev + 16] or devset
    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    try:
        base, base_took = timed(evaluate, program)
    except Exception:
        return program
    base_took = max(1.0, base_took)
    per_eval = base_took * max(1.0, len(fitset) / 16.0) * (16.0 / max(len(devset), 16))
    per_eval = max(per_eval, 0.5 * base_took)
    reserve = 1.3 * base_took + 90
    if api.time_left() > 2 * BREADTH * per_eval * 1.25 + reserve + 60:
        depth = 2
    elif api.time_left() > BREADTH * per_eval * 1.25 + reserve + 30:
        depth = 1
    else:
        return program
    try:
        copro = dspy.COPRO(prompt_model=api.proposer_lm(), metric=api.metric, breadth=BREADTH, depth=depth,
                           init_temperature=1.0, track_stats=False)
        best = copro.compile(program, trainset=fitset,
                             eval_kwargs=dict(num_threads=16, display_progress=False))
    except Exception:
        return program
    if best is None or api.time_left() < 1.2 * base_took + 10:
        return program
    try:
        s, took = timed(evaluate, best)
    except Exception:
        return program
    if s >= base and took <= 1.1 * base_took + 15:
        api.handover(best)
        return best
    return program
