"""Single call per galaxy, instruction and labeled examples chosen jointly by dspy.MIPROv2.

The proposer (api.proposer_lm) writes candidate instructions (no data summary or program source, since the inputs
are images); candidate example sets are labeled pool galaxies (no bootstrapped demos: the model's own replies were
constant). MIPROv2's Bayesian search scores instruction x example-set combinations on minibatches of pool galaxies
with api.metric. Before it starts, a two-example program is compared with the stored prompt on held-out pool
galaxies and the better one handed over, so a MIPROv2 run that fails or runs out of time still leaves a candidate.
The trial count is sized from the measured speed of the model.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "MIPROv2 jointly picks proposer-written instructions and labeled pool examples for the single call, sized to the clock, after a labeled-example safety handover."

OUT = next(iter(api.GalaxyVotes.output_fields))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


def mean_rmse(program, devset):
    errs = parallel(lambda e: api.galaxy_rmse(e, api.values_of(program(image=e.image))), devset)
    return sum(errs) / len(errs)


def run_mipro(program, train, val, num_candidates, num_trials, minibatch_size):
    tele = dspy.MIPROv2(metric=api.metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                        num_candidates=num_candidates, max_bootstrapped_demos=0, max_labeled_demos=3,
                        num_threads=16, seed=0, verbose=False)
    kwargs = dict(trainset=train, valset=val, num_trials=num_trials, minibatch=True,
                  minibatch_size=minibatch_size, minibatch_full_eval_steps=5, program_aware_proposer=False,
                  data_aware_proposer=False, fewshot_aware_proposer=False, tip_aware_proposer=True)
    try:
        return tele.compile(program, requires_permission_to_run=False, **kwargs)
    except TypeError:
        return tele.compile(program, **kwargs)


def search(program):
    best = program
    pool = api.pool()
    rng = random.Random(11)
    rng.shuffle(pool)
    n = len(pool)
    nhold = min(24, max(2, n // 5))
    nval = min(40, max(3, n // 4))
    hold, val, rest = pool[:nhold], pool[nhold:nhold + nval], pool[nhold + nval:]
    if not rest:
        return best
    complete = [e for e in rest if all(v is not None for v in e.fractions)] or rest
    train = [e.copy(**{OUT: e.answer}).with_inputs("image") for e in complete[:300]]

    # Safety net: stored prompt versus the same prompt with two labeled examples, on held-out galaxies.
    t0 = time.time()
    best_score = mean_rmse(best, hold)
    cost = max(time.time() - t0, 1.0)
    if len(train) >= 2 and api.time_left() > cost * 3 + 30:
        cand = Program()
        cand.predict.demos = train[:2]
        s = mean_rmse(cand, hold)
        if s < best_score:
            best, best_score = cand, s
            api.handover(best)

    left = api.time_left()
    per_galaxy = cost * 1.5 / max(len(hold), 1)
    minibatch_size = max(2, min(20, len(val)))
    trial_cost = per_galaxy * minibatch_size * 2 + per_galaxy * len(val) / 5 * 2 + 2
    proposal_cost = 90 if left > 600 else 30
    num_candidates = 6 if left > 600 else 3
    num_trials = int((left * 0.6 - proposal_cost - per_galaxy * len(val) * 2) / trial_cost)
    num_trials = max(3, min(40, num_trials))
    if left < proposal_cost + trial_cost * 3 + 30:
        return best

    compiled = run_mipro(Program(), train, val, num_candidates, num_trials, minibatch_size)
    if compiled is None:
        return best
    if api.time_left() > cost * 2 + 20:
        s = mean_rmse(compiled, hold)
        if s < best_score:
            best, best_score = compiled, s
            api.handover(best)
    else:
        best = compiled
        api.handover(best)
    return best


def optimise(program):
    api.handover(program)
    try:
        return search(program)
    except Exception:
        return None
