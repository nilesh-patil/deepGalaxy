"""One call per galaxy in the ten-line format, starting from an explicit instruction that lists every line. In
its optimisation step, dspy.MIPROv2 in zero-shot mode (no examples) has the proposer model write instruction
candidates, then searches among them on pool minibatches with api.metric. The number of trials is sized from the
measured speed so the run fits the clock. The base program is handed over first. MIPROv2's program is handed
over only if it beats the base on a separate held-out pool slice. Replies are read with the standard parser,
then normalised per question and clipped."""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("MIPROv2 zero-shot instruction search (proposer-written instructions, Bayesian selection on pool "
        "minibatches) from an explicit ten-line instruction; kept only if better on a held-out pool slice.")

FORMAT = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
INSTRUCTIONS = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered "
                "ten questions about its shape. For each question, estimate what percentage of volunteers chose "
                "each answer. Reply with exactly the ten lines below and nothing else, in this order, replacing "
                "every N with a whole number from 0 to 100; the numbers on each line add up to 100.\n" + FORMAT)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        try:
            vals = api.parse(api.ask(self.predict, image))
        except Exception:
            vals = [api.NO_VALUE] * api.N_VALUES
        return api.result(api.clip(api.normalise(vals)))


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def run_mipro(program, trainset, valset, num_trials, n_cand, minibatch_size):
    full = dict(trainset=trainset, valset=valset, num_trials=num_trials, max_bootstrapped_demos=0,
                max_labeled_demos=0, minibatch=True, minibatch_size=minibatch_size,
                minibatch_full_eval_steps=5, program_aware_proposer=True, data_aware_proposer=False,
                tip_aware_proposer=True, fewshot_aware_proposer=False)
    attempts = [dict(full, requires_permission_to_run=False), full,
                dict(trainset=trainset, valset=valset, num_trials=num_trials, max_bootstrapped_demos=0,
                     max_labeled_demos=0, minibatch_size=minibatch_size, data_aware_proposer=False,
                     fewshot_aware_proposer=False)]
    last = None
    for kwargs in attempts:
        mipro = dspy.MIPROv2(metric=api.metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                             num_candidates=n_cand, num_threads=16, seed=0)
        try:
            return mipro.compile(program.deepcopy(), **kwargs)
        except TypeError as err:
            last = err
            continue
    raise last if last else RuntimeError("MIPROv2 did not run")


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(3).shuffle(pool)
    n_hold = min(30, max(4, len(pool) // 4))
    hold, rest = pool[:n_hold], pool[n_hold:]
    n_val = min(40, max(4, len(rest) // 2))
    valset = rest[:n_val]
    trainset = rest[n_val:n_val + 200] or list(valset)

    best = program
    t0 = time.time()
    try:
        best_score = score(program, hold)
    except Exception:
        best_score = float("-inf")
    wave = max((time.time() - t0) / max(math.ceil(len(hold) / 16), 1), 1.0)
    api.handover(best)

    budget = api.time_left() - 2.0 * wave * math.ceil(len(hold) / 16) - 150
    if budget <= 0:
        return best
    minibatch_size = min(12, len(valset))
    full_waves = math.ceil(len(valset) / 16)
    trial_waves = math.ceil(minibatch_size / 16)
    num_trials = int((budget / wave - full_waves) / (trial_waves + full_waves / 5.0))
    num_trials = max(3, min(30, num_trials))
    n_cand = max(3, min(10, num_trials // 2))

    try:
        cand = run_mipro(program, trainset, valset, num_trials, n_cand, minibatch_size)
    except Exception:
        api.handover(best)
        return best
    if api.time_left() > wave * math.ceil(len(hold) / 16) + 10:
        try:
            s = score(cand, hold)
        except Exception:
            s = float("-inf")
        if s > best_score:
            best, best_score = cand, s
    api.handover(best)
    return best
