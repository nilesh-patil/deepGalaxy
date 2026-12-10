"""The single call (stored prompt as the starting instruction, ten-line format, standard parser) optimised by
MIPROv2. The proposer writes candidate instructions (not data-, program- or demo-aware, so no images reach it).
Candidate example sets hold up to three labelled pool galaxies and at most one bootstrapped one. The earlier run
asked for zero bootstrapped examples, which makes DSPy's demo-set step draw from an empty range; it failed after
26 s and kept the program as written. A Bayesian search over instruction and example-set pairs runs on pool
minibatches, with the number of trials sized to the clock. Replies are divided per question by their sum and
clipped."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single call; MIPROv2 (demo step fixed so it actually runs) jointly picks a proposer-written instruction and up to 3 labelled + 1 bootstrapped example galaxies, trials sized to the clock."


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


def make_mipro(cands):
    full = dict(metric=api.metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                num_candidates=cands, max_bootstrapped_demos=1, max_labeled_demos=3, num_threads=16,
                init_temperature=1.0, verbose=False, track_stats=False, seed=0)
    try:
        return dspy.MIPROv2(**full)
    except TypeError:
        for key in ("track_stats", "verbose", "init_temperature"):
            full.pop(key, None)
        return dspy.MIPROv2(**full)


def run_compile(tp, program, trainset, valset, trials, mb, use_mb):
    kwargs = dict(trainset=trainset, valset=valset, num_trials=trials, minibatch=use_mb,
                  program_aware_proposer=False, data_aware_proposer=False, fewshot_aware_proposer=False,
                  requires_permission_to_run=False)
    if use_mb:
        kwargs.update(minibatch_size=mb, minibatch_full_eval_steps=4)
    try:
        return tp.compile(program, **kwargs)
    except TypeError:
        kwargs.pop("requires_permission_to_run", None)
        return tp.compile(program, **kwargs)


def optimise(program):
    api.handover(program)
    out_name = list(api.GalaxyVotes.output_fields.keys())[0]
    pool = [as_demo(ex, out_name) for ex in api.pool()]
    random.Random(4).shuffle(pool)
    n = len(pool)
    short = api.time_left() < 600 or n < 100
    try:
        if short:
            valset, trainset = pool[:6], pool[6:]
            trials, mb, cands, use_mb = 2, 4, 2, False
        else:
            valset, trainset = pool[:40], pool[40:440]
            start = time.time()
            dspy.Evaluate(devset=valset[:16], metric=api.metric, num_threads=16, display_progress=False)(program)
            lat = max(2.0, time.time() - start) * 1.4
            full = lat * len(valset) / 16.0
            budget = api.time_left() * 0.6 - 150.0 - full
            trials = int(budget / (lat + full / 4.0))
            if trials < 2:
                return program
            trials = min(trials, 24)
            mb, cands, use_mb = 16, 5, True
        tp = make_mipro(cands)
        best = run_compile(tp, program, trainset, valset, trials, mb, use_mb)
    except Exception:
        return program
    api.handover(best)
    return best
