"""The single call (stored prompt, ten-line format, standard parser) optimised by MIPROv2. The proposer writes
candidate instructions (not data-, program- or demo-aware, so no images reach it). Candidate sets of up to four
labelled pool galaxies are drawn. A Bayesian search over instruction and example-set pairs runs on minibatches,
with the number of trials sized to the clock. Replies are divided per question by their sum and clipped."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single call; MIPROv2 jointly picks a proposer-written instruction and up to four labelled example galaxies, minibatch trials sized to the clock."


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


def run_compile(tp, program, trainset, valset, trials, mb):
    kwargs = dict(trainset=trainset, valset=valset, num_trials=trials, minibatch=True, minibatch_size=mb,
                  minibatch_full_eval_steps=4, program_aware_proposer=False, data_aware_proposer=False,
                  fewshot_aware_proposer=False, requires_permission_to_run=False)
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
            trials, mb, cands = 2, 4, 2
        else:
            valset, trainset = pool[:40], pool[40:440]
            start = time.time()
            dspy.Evaluate(devset=valset[:16], metric=api.metric, num_threads=16, display_progress=False)(program)
            lat = max(2.0, time.time() - start) * 1.6
            full = lat * len(valset) / 16.0
            budget = api.time_left() * 0.6 - 120.0 - full
            trials = int(budget / (lat + full / 4.0))
            if trials < 2:
                return program
            trials = min(trials, 20)
            mb, cands = 16, 5
        tp = dspy.MIPROv2(metric=api.metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                          num_candidates=cands, max_bootstrapped_demos=0, max_labeled_demos=4, num_threads=16,
                          init_temperature=1.0, verbose=False, track_stats=False, seed=0)
        best = run_compile(tp, program, trainset, valset, trials, mb)
    except Exception:
        return program
    api.handover(best)
    return best
