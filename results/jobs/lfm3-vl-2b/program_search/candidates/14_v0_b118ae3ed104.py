"""The per-question 'how many of ten volunteers' digit reader of c2c18bf84ed0. Its instructions are searched by
dspy.MIPROv2 instead of GEPA alone.

MIPROv2 runs zero-shot, with no demos. The proposer writes several instruction candidates for each of the ten
predictors. Optuna then tries combinations on minibatches of pool galaxies with api.metric, with periodic full
evaluations. The combination search can move all ten instructions at once, where GEPA moves one predictor per
step.

Trials are sized from a measured evaluation time. The result is handed over if its projected scoring time is
under the limit. Any time left is spent on GEPA chunks starting from the MIPROv2 result. If MIPROv2 fails
(missing dependency, interface), the step falls back to GEPA alone. The zero-shot program is handed over first.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Per-question digit-expectation reader; dspy.MIPROv2 (zero-shot, proposer as prompt model) searches the ten "
        "instructions jointly on minibatches, then GEPA chunks refine with the time left; time-guarded handovers.")

DIGITS = [str(d) for d in range(10)]
LIMIT = 950.0


def nice(name):
    return name.replace("-", " ")


def parents(question):
    return [(pq, pa) for (pq, pa), follows in api.FOLLOW_UP.items() if question in follows]


def context(question):
    ps = parents(question)
    if not ps:
        return ""
    said = " or ".join(f"'{nice(a)}' to '{nice(p)}'" for p, a in ps)
    return f" This question was asked only of volunteers who had answered {said}."


def instructions(question):
    answers = ", ".join(f"'{nice(x)}'" for x in api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            f"Ten Galaxy Zoo volunteers were asked '{nice(question)}' with the possible answers {answers}."
            f"{context(question)} Volunteers often disagree when a galaxy is unclear.\n"
            "Judging from this image, how many of the ten volunteers chose the answer named on the 'choice' line "
            "below? Reply with a single digit from 0 to 9 (9 means nine or all ten), nothing else.")


def signature(question):
    return api.GalaxyVotes.with_instructions(instructions(question)).append(
        "choice", dspy.InputField(desc="the answer whose number of volunteers (out of ten) to estimate"), type_=str)


def expected_fraction(probs):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    weight, mass = 0.0, 0.0
    for d in DIGITS:
        p = probs.get(d)
        if isinstance(p, (int, float)):
            weight += int(d) * float(p)
            mass += float(p)
    if mass <= 0:
        return api.NO_VALUE
    return (weight / mass) / 10.0


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.per_question = {q: dspy.Predict(signature(q)) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q, answers in api.QUESTIONS.items():
            vals = []
            for a in answers:
                probs = api.ask_probabilities(self.per_question[q], image, DIGITS, max_tokens=2, choice=nice(a))
                vals.append(expected_fraction(probs))
            found[q] = vals
        return api.result(api.clip(api.normalise(api.values(found))))


def remaining():
    left = api.time_left()
    return 600.0 if math.isinf(left) else left


def timed(program, devset):
    started = time.time()
    dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)(program)
    elapsed = time.time() - started
    return elapsed, elapsed / max(1, len(devset)) * 300.0


def run_mipro(program, trainset, valset, trials, ncand, mb, steps):
    opt = dspy.MIPROv2(metric=api.metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                       num_candidates=ncand, num_threads=16, max_bootstrapped_demos=0, max_labeled_demos=0,
                       init_temperature=1.0, seed=0)
    kwargs = dict(trainset=trainset, valset=valset, num_trials=trials, max_bootstrapped_demos=0,
                  max_labeled_demos=0, minibatch=True, minibatch_size=mb, minibatch_full_eval_steps=steps,
                  program_aware_proposer=False, data_aware_proposer=False, tip_aware_proposer=True,
                  fewshot_aware_proposer=False)
    try:
        return opt.compile(program, requires_permission_to_run=False, **kwargs)
    except TypeError as err:
        if "requires_permission_to_run" not in str(err):
            raise
        return opt.compile(program, **kwargs)


def gepa_chunks(best, trainset, valset, probe, per):
    first = True
    while True:
        left = remaining()
        calls = int(0.5 * left / per)
        if first:
            calls = min(calls, 80)
        calls = min(calls, 300)
        if calls < len(valset) + 10 or left < 90:
            break
        try:
            gepa = dspy.GEPA(metric=api.metric, max_metric_calls=calls, reflection_lm=api.proposer_lm(),
                             reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=0)
            started = time.time()
            cand = gepa.compile(best, trainset=trainset, valset=valset)
            per = max(1.0, (time.time() - started) / max(1, calls))
        except Exception:
            break
        first = False
        if remaining() < 45:
            break
        try:
            _, projected = timed(cand, probe)
        except Exception:
            projected = math.inf
        if projected <= LIMIT:
            best = cand
            api.handover(best)
        else:
            break
    return best


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(3).shuffle(pool)
    n = len(pool)
    nval = min(32, max(4, n // 3))
    valset = pool[:nval]
    trainset = pool[nval:nval + 200]
    if not trainset:
        return program

    probe = trainset[:16]
    batch = 60.0
    try:
        elapsed, _ = timed(program, probe)
        batch = max(5.0, elapsed)
    except Exception:
        pass

    best = program
    left = remaining()
    mb = min(16, nval)
    full = batch * math.ceil(nval / 16.0)
    budget = 0.6 * left - 3.0 * full - 120.0
    trials = int(budget / batch)
    if trials >= 3:
        trials = min(trials, 24)
        steps = max(2, min(5, trials // 3))
        cand = None
        try:
            cand = run_mipro(program, trainset, valset, trials, 5, mb, steps)
        except Exception:
            cand = None
        if cand is not None and remaining() > 30:
            try:
                _, projected = timed(cand, probe)
            except Exception:
                projected = math.inf
            if projected <= LIMIT:
                best = cand
                api.handover(best)

    per = max(1.0, batch / 3.0)
    return gepa_chunks(best, trainset, valset[:16], probe, per)
