"""The single call (stored prompt plus conditional and split framing, ten-line format, standard parser), with its
instruction rewritten by dspy.COPRO, using the proposer as prompt model. There are no examples. GEPA and MIPROv2
both ended with the program as written; COPRO did produce rewrites, but the last rewrite was chosen along with
examples and ran slowly. Here COPRO's breadth and depth are sized to the clock, and it scores rewrites on 32 pool
galaxies. Its pick is handed over only if it beats the starting program on 48 other held-out pool galaxies. It
must also take less than 2.5 times as long there, which keeps scoring inside the limit. Replies are divided per
question by their sum and clipped."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Instruction-only COPRO (proposer as prompt model) on the single call, kept only if it beats the start on 48 held-out pool galaxies and stays fast."

EXTRA = ("\nFor a follow-up question, give the percentages among the volunteers who were asked it, as if the "
         "earlier answer that leads to it were true. Volunteers often disagree, so the votes are usually split "
         "between the answers. Write only the ten answer lines.")

SLOWEST = 2.5


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = (api.stored_prompt() or api.SEED_INSTRUCTIONS) + EXTRA
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def score_of(result):
    try:
        return float(result.score)
    except AttributeError:
        return float(result)


def make_evaluate(devset):
    try:
        return dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False,
                             max_errors=10 * len(devset) + 10)
    except TypeError:
        return dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)


def make_copro(breadth, depth):
    full = dict(prompt_model=api.proposer_lm(), metric=api.metric, breadth=breadth, depth=depth,
                init_temperature=1.0, track_stats=False)
    try:
        return dspy.COPRO(**full)
    except TypeError:
        full.pop("track_stats", None)
        full.pop("init_temperature", None)
        return dspy.COPRO(**full)


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(31).shuffle(pool)
    n = len(pool)
    short = api.time_left() < 600 or n < 100
    if short:
        devset, copro_set = pool[:5], pool[5:10]
    else:
        devset, copro_set = pool[:48], pool[48:80]
    if not devset or not copro_set:
        return program
    evaluate = make_evaluate(devset)

    t0 = time.time()
    try:
        base_score = score_of(evaluate(program))
    except Exception:
        return program
    base_t = max(2.0, time.time() - t0)

    per_copro = base_t * len(copro_set) / float(len(devset))
    breadth = 2 if short else 4
    budget = api.time_left() - base_t * SLOWEST * 1.2 - 30.0
    depth = int(budget / (breadth * per_copro * 2.0 + 60.0))
    depth = min(depth, 1 if short else 3)
    if depth < 1:
        return program
    try:
        copro = make_copro(breadth, depth)
        tuned = copro.compile(program, trainset=copro_set,
                              eval_kwargs=dict(num_threads=16, display_progress=False))
    except Exception:
        return program
    if api.time_left() < base_t * SLOWEST + 10.0:
        return program
    t0 = time.time()
    try:
        s = score_of(evaluate(tuned))
    except Exception:
        return program
    dt = time.time() - t0
    if s > base_score and dt < base_t * SLOWEST:
        api.handover(tuned)
        return tuned
    return program
