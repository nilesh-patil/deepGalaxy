"""The single call (stored prompt as the starting instruction, ten-line format, standard parser) optimised in
two stages. In the first stage, for about half the clock, sets of three labelled pool galaxies are made by
dspy.LabeledFewShot and scored with api.metric on 32 held-out pool galaxies. The best set is handed over. In the
second stage, dspy.COPRO, with the proposer as prompt model, writes and refines candidate instructions for that
program with its examples kept. Its breadth and depth are sized to the clock, and candidates are scored on 24
other pool galaxies. COPRO's pick is handed over only if it also beats the example-only program on the 32
held-out galaxies. Replies are divided per question by their sum and clipped."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single call; random search picks 3 labelled example galaxies, then COPRO (proposer as prompt model) rewrites the instruction with the examples kept; kept only if it wins on held-out pool galaxies."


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
    out_name = list(api.GalaxyVotes.output_fields.keys())[0]
    pool = [as_demo(ex, out_name) for ex in api.pool()]
    random.Random(23).shuffle(pool)
    n = len(pool)
    short = api.time_left() < 600 or n < 100
    if short:
        valset, copro_set, trainset = pool[:5], pool[5:10], pool[10:]
    else:
        valset, copro_set, trainset = pool[:32], pool[32:56], pool[56:856]
    if len(trainset) < 3 or not valset or not copro_set:
        return program
    evaluate = make_evaluate(valset)

    # Stage 1: labelled example sets, about half the clock.
    stage_end = api.time_left() * 0.5
    rng = random.Random(9)
    best, best_score, per_eval, failures = None, None, None, 0
    while failures < 5:
        need = per_eval * 1.3 + 10.0 if per_eval else 20.0
        if api.time_left() < need:
            break
        if best is not None and api.time_left() - need < stage_end:
            break
        subset = rng.sample(trainset, 3)
        try:
            cand = dspy.LabeledFewShot(k=3).compile(program, trainset=subset, sample=False)
        except Exception:
            failures += 1
            continue
        t0 = time.time()
        try:
            s = score_of(evaluate(cand))
        except Exception:
            failures += 1
            continue
        dt = time.time() - t0
        per_eval = dt if per_eval is None else max(per_eval, dt)
        if best_score is None or s > best_score:
            best, best_score = cand, s
            api.handover(best)
    if best is None or per_eval is None:
        return program

    # Stage 2: COPRO rewrites the instruction, examples kept.
    per_copro = per_eval * len(copro_set) / float(len(valset))
    breadth = 2 if short else 4
    budget = api.time_left() - per_eval * 1.3 - 30.0
    depth = int(budget / (breadth * per_copro * 1.2 + 60.0))
    depth = min(depth, 1 if short else 3)
    if depth < 1:
        return best
    try:
        copro = make_copro(breadth, depth)
        tuned = copro.compile(best, trainset=copro_set,
                              eval_kwargs=dict(num_threads=16, display_progress=False))
    except Exception:
        return best
    if api.time_left() < per_eval * 1.2 + 10.0:
        return best
    try:
        s = score_of(evaluate(tuned))
    except Exception:
        return best
    if s > best_score:
        api.handover(tuned)
        return tuned
    return best
