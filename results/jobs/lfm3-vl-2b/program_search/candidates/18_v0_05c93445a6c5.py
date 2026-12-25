"""Token probabilities of Yes and No, through ten per-question predictors. The answer being judged is passed on a
'choice' line that names it and says in plain words what it looks like. The model is asked whether one typical
volunteer looking at this image would choose that answer. The value is the expected value over the answer tokens
(Yes = 1, No = 0). Each question's values are divided by their sum and clipped. Every question is asked, one
call per answer.

b0d743c2aca7 and fc38a83d350c had the largest gaps to their constant answers of all candidates: the Yes
probability carries the most about the individual galaxy. Their level was badly off, and nothing was optimised.
Here dspy.GEPA (the proposer as reflection model) rewrites the ten instructions.

The metric's score is exactly api.metric's. Its feedback adds, for the predictor being reflected on, that
question's values for this galaxy next to the volunteers' fractions, so the reflection sees which way each
answer's level is off. GEPA runs in time-sized chunks, and a chunk is handed over only if the projected scoring
time is under the limit.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Per-question Yes/No reader ('would a typical volunteer choose the answer on the choice line?'), P(Yes) "
        "as the value; GEPA rewrites the ten instructions with per-question value-vs-volunteer feedback, time-guarded.")

YES = ("Yes", "yes")
NO = ("No", "no")
OPTIONS = list(YES) + list(NO)
LIMIT = 850.0

MEANING = {
    ("smooth-or-featured", "smooth"): "a smooth, featureless blob of light with no disk, arms, bar or clumps",
    ("smooth-or-featured", "featured-or-disk"): "shows a disk or any structure: arms, a bar, a ring, dust lanes, clumps, or an edge-on disk",
    ("smooth-or-featured", "artifact"): "not a galaxy at all: a star, a satellite trail or an image defect",
    ("disk-edge-on", "yes"): "the disk is seen from the side, as a thin streak of light",
    ("disk-edge-on", "no"): "the disk is seen face-on or tilted, not as a thin streak",
    ("has-spiral-arms", "yes"): "curved arms winding out from the centre are visible",
    ("has-spiral-arms", "no"): "no spiral arm pattern is visible",
    ("bar", "yes"): "a straight bright band runs through the centre",
    ("bar", "no"): "no straight bar runs through the centre",
    ("bar", "strong"): "a clear, prominent straight bar runs through the centre",
    ("bar", "weak"): "a faint, short straight bar runs through the centre",
    ("bulge-size", "none"): "no central bulge at all",
    ("bulge-size", "no"): "no central bulge at all",
    ("bulge-size", "no-bulge"): "no central bulge at all",
    ("bulge-size", "just-noticeable"): "a central bulge that is only just noticeable",
    ("bulge-size", "small"): "a small central bulge",
    ("bulge-size", "obvious"): "a clear, obvious central bulge",
    ("bulge-size", "moderate"): "a central bulge of moderate size",
    ("bulge-size", "large"): "a large central bulge",
    ("bulge-size", "dominant"): "a bulge that dominates the whole galaxy",
    ("how-rounded", "completely-round"): "a circular blob",
    ("how-rounded", "round"): "a circular blob",
    ("how-rounded", "in-between"): "an oval, elongated but not long and thin",
    ("how-rounded", "cigar-shaped"): "long and thin like a cigar",
    ("how-rounded", "cigar"): "long and thin like a cigar",
    ("edge-on-bulge", "rounded"): "a rounded bulge at the centre of the edge-on disk",
    ("edge-on-bulge", "boxy"): "a boxy, square bulge at the centre of the edge-on disk",
    ("edge-on-bulge", "none"): "a thin line with no bulge",
    ("edge-on-bulge", "no-bulge"): "a thin line with no bulge",
    ("bulge-shape", "rounded"): "a rounded bulge at the centre of the edge-on disk",
    ("bulge-shape", "boxy"): "a boxy, square bulge at the centre of the edge-on disk",
    ("bulge-shape", "none"): "a thin line with no bulge",
    ("bulge-shape", "no-bulge"): "a thin line with no bulge",
    ("spiral-winding", "tight"): "arms wrapped closely around the centre",
    ("spiral-winding", "medium"): "arms neither tightly nor loosely wound",
    ("spiral-winding", "loose"): "arms opening out widely",
    ("spiral-arm-count", "1"): "exactly one spiral arm",
    ("spiral-arm-count", "2"): "exactly two spiral arms",
    ("spiral-arm-count", "3"): "exactly three spiral arms",
    ("spiral-arm-count", "4"): "exactly four spiral arms",
    ("spiral-arm-count", "more-than-4"): "more than four spiral arms",
    ("spiral-arm-count", "cant-tell"): "arms too faint or unclear to count",
    ("merging", "none"): "undisturbed, no sign of interaction",
    ("merging", "minor-disturbance"): "slightly disturbed: mild asymmetry or a faint tidal feature",
    ("merging", "major-disturbance"): "strongly disturbed: distorted shape or long tidal tails",
    ("merging", "merger"): "two galaxies overlapping or joined together",
    ("merging", "yes"): "disturbed or merging with another galaxy",
    ("merging", "no"): "looks undisturbed",
}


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


def choice_text(question, answer):
    meaning = MEANING.get((question, answer))
    if meaning:
        return f"'{nice(answer)}' ({meaning})"
    return f"'{nice(answer)}'"


def instructions(question):
    answers = ", ".join(f"'{nice(x)}'" for x in api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            f"Galaxy Zoo volunteers were asked '{nice(question)}' with the possible answers {answers}."
            f"{context(question)} Each volunteer chose exactly one answer; volunteers agree when the galaxy is "
            "clear and disagree when it is unclear.\n"
            "Imagine one typical volunteer looking at this image. Would that volunteer choose the answer described "
            "on the 'choice' line below? Reply with only Yes or No.")


def signature(question):
    return api.GalaxyVotes.with_instructions(instructions(question)).append(
        "choice", dspy.InputField(desc="the answer the volunteer might choose"), type_=str)


def total(probs, options):
    got = 0.0
    for o in options:
        p = probs.get(o)
        if isinstance(p, (int, float)):
            got += float(p)
    return got


def yes_value(probs):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    y = total(probs, YES)
    n = total(probs, NO)
    if y + n <= 0:
        return api.NO_VALUE
    return y / (y + n)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.per_question = {q: dspy.Predict(signature(q)) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q, answers in api.QUESTIONS.items():
            vals = []
            for a in answers:
                probs = api.ask_probabilities(self.per_question[q], image, OPTIONS, max_tokens=2,
                                              choice=choice_text(q, a))
                vals.append(yes_value(probs))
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
            detail = (f"For '{q}' on this galaxy (the program's value is the Yes probability for each answer, "
                      "divided by their sum): " + "; ".join(parts) + ".")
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
    random.Random(12).shuffle(pool)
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
