"""The per-question 'how many of ten volunteers' digit reader of c2c18bf84ed0: one short call per answer, the answer
on a 'choice' line, the expected digit over the 0-9 token probabilities as tens of percent, divided by its sum per
question and clipped.

Every candidate so far loses most to a wrong level. Even the best ones are further from the volunteers than the
mean answer, because the model's average count per answer is off. GEPA can only fix this as far as its
reflection sees it. api.metric's feedback names the three worst questions of a galaxy without saying which way
each answer is off.

So GEPA here gets a metric whose score is exactly api.metric's. Its feedback adds, for the predictor being
reflected on (GEPA passes its name), that question's values for this galaxy next to the volunteers' fractions.
The reflection model then sees, e.g., that 'artifact' is given a large share when volunteers gave almost none,
and can write that into the question's instruction.

GEPA (the proposer as reflection model) runs in time-sized chunks with a fresh seed each. A chunk is handed over
only if the measured time projects the 300-galaxy scoring under the limit.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Per-question digit-expectation reader; GEPA with per-predictor feedback that shows that question's values "
        "next to the volunteers' fractions (score = api.metric), so reflection can fix levels; time-guarded.")

DIGITS = [str(d) for d in range(10)]
LIMIT = 900.0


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


def question_of(pred_name):
    if not pred_name:
        return None
    best = None
    for q in api.QUESTIONS:
        if f"'{q}'" in pred_name or f'"{q}"' in pred_name:
            return q
        if q in pred_name and (best is None or len(q) > len(best)):
            best = q
    return best


def pct(v):
    if not isinstance(v, (int, float)):
        return "nothing read"
    return f"{int(round(100.0 * float(v)))}%"


def feedback_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    base = api.metric(gold, pred, trace, pred_name, pred_trace)
    q = question_of(pred_name)
    if q is None:
        return base
    score = float(getattr(base, "score", base))
    text = str(getattr(base, "feedback", "") or "")
    try:
        sl = api.question_slice(q)
        got = list(api.values_of(pred))[sl]
        want = list(gold.fractions)[sl]
        if all(w is None for w in want):
            detail = f"Nobody was asked '{q}' for this galaxy, so this question is not scored here."
        else:
            parts = [f"'{a}': program {pct(g)}, volunteers {pct(w)}"
                     for a, g, w in zip(api.QUESTIONS[q], got, want)]
            detail = (f"For '{q}' on this galaxy (the program's value is the expected count of ten for each "
                      "answer, divided by their sum): " + "; ".join(parts) + ".")
    except Exception:
        return base
    return dspy.Prediction(score=score, feedback=(text + " " + detail).strip())


def remaining():
    left = api.time_left()
    return 600.0 if math.isinf(left) else left


def timed(program, devset):
    started = time.time()
    dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)(program)
    elapsed = time.time() - started
    return elapsed, elapsed / max(1, len(devset)) * 300.0


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(14).shuffle(pool)
    n = len(pool)
    nval = min(16, max(2, n // 3))
    valset = pool[:nval]
    trainset = pool[nval:nval + 300]
    if not trainset:
        return program

    probe = trainset[:16]
    per = 8.0
    try:
        elapsed, _ = timed(program, probe)
        per = max(elapsed / 3.0, 1.0)
    except Exception:
        pass

    best = program
    first = True
    chunk = 0
    while True:
        left = remaining()
        calls = int(0.5 * left / per)
        if first:
            calls = min(calls, 80)
        calls = min(calls, 300)
        if calls < nval + 10 or left < 90:
            break
        try:
            gepa = dspy.GEPA(metric=feedback_metric, max_metric_calls=calls, reflection_lm=api.proposer_lm(),
                             reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=chunk)
            started = time.time()
            cand = gepa.compile(best, trainset=trainset, valset=valset)
            per = max(1.0, (time.time() - started) / max(1, calls))
        except Exception:
            break
        first = False
        chunk += 1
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
