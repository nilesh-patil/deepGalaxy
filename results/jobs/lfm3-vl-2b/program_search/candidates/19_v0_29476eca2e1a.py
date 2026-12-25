"""The per-question 'how many of ten volunteers' digit reader of c2c18bf84ed0 (answer on a 'choice' line,
expected digit over the 0-9 token probabilities as tens of percent, divided by its sum per question, clipped).
Each of the ten predictors also holds one example: a pool galaxy's image, one of its answers on the 'choice'
line, and the real count of ten for that answer as the assistant's digit.

In 247e9867445f one example per answer gained about 0.01 over the plain reader. In c2c18bf84ed0 GEPA gained more,
but the two were never combined. The optimisation step does both in turn:

1. For about the first 60% of the time, a random search over the example galaxy: one pool galaxy, a random
   answer of each of its questions. The examples are installed with dspy.LabeledFewShot and each choice is scored
   with api.metric on held-out pool galaxies. If examples on every question project too slow a scoring, the
   search keeps them only on the first question and the yes/no questions.
2. Then GEPA chunks rewrite the ten instructions of the best program; the examples stay on.

Every handover is time-guarded by a measured projection of the 300-galaxy scoring.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Per-question digit reader with one real pool galaxy as image example per question (LabeledFewShot random "
        "search on api.metric), then GEPA rewrites the ten instructions with the examples kept; time-guarded.")

DIGITS = [str(d) for d in range(10)]
LIMIT = 900.0
INDEX = {qa: i for i, qa in enumerate(api.ANSWERS)}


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
            f"{context(question)} Volunteers agree when the galaxy is clear and split when it is unclear; any "
            "galaxy shown before this one comes with its real count.\n"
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


class Holder(dspy.Module):
    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor

    def forward(self, **kwargs):
        return self.predictor(**kwargs)


def count_of_ten(f):
    return min(9, int(10.0 * f + 0.5))


def make_demo(ex, question, answer, in_name, out_name):
    f = ex.fractions[INDEX[(question, answer)]]
    if not isinstance(f, (int, float)):
        return None
    d = ex.copy()
    d[in_name] = ex.image
    d["choice"] = nice(answer)
    d[out_name] = str(count_of_ten(f))
    return d


def install(program, galaxy, scope, rng, in_name, out_name):
    cand = program.deepcopy()
    for q in api.QUESTIONS:
        if q not in scope:
            continue
        demos = [d for d in (make_demo(galaxy, q, a, in_name, out_name) for a in api.QUESTIONS[q])
                 if d is not None]
        if not demos:
            continue
        demo = rng.choice(demos)
        got = dspy.LabeledFewShot(k=1).compile(Holder(cand.per_question[q]), trainset=[demo])
        cand.per_question[q] = got.predictor
    return cand


def timed_score(program, devset):
    started = time.time()
    r = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)(program)
    s = float(getattr(r, "score", r))
    elapsed = time.time() - started
    return s, elapsed / max(1, len(devset)) * 300.0, elapsed


def timed(program, devset):
    started = time.time()
    dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)(program)
    elapsed = time.time() - started
    return elapsed, elapsed / max(1, len(devset)) * 300.0


def answered(ex):
    return sum(1 for v in ex.fractions if v is not None)


def remaining():
    left = api.time_left()
    return 600.0 if math.isinf(left) else left


def gepa_chunks(best, trainset, valset, probe, per):
    first = True
    chunk = 0
    while True:
        left = remaining()
        calls = int(0.5 * left / per)
        if first:
            calls = min(calls, 60)
        calls = min(calls, 250)
        if calls < len(valset) + 10 or left < 90:
            break
        try:
            gepa = dspy.GEPA(metric=api.metric, max_metric_calls=calls, reflection_lm=api.proposer_lm(),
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


def optimise(program):
    api.handover(program)
    start_left = remaining()
    first_q = api.FIRST_QUESTION
    sig = program.per_question[first_q].signature
    in_name = next(iter(sig.input_fields))
    out_name = next(iter(sig.output_fields))

    pool = api.pool()
    rng = random.Random(13)
    rng.shuffle(pool)
    n = len(pool)
    nval = min(32, max(4, n // 2))
    valset, rest = pool[:nval], pool[nval:]
    if not rest:
        return program
    rich = sorted(rest[:400], key=lambda e: -answered(e))[:60]

    best = program
    spent = 60.0
    try:
        best_score, _, spent = timed_score(program, valset)
    except Exception:
        best_score = -math.inf

    core = {q for q in api.QUESTIONS if q == api.FIRST_QUESTION or len(api.QUESTIONS[q]) == 2}
    scopes = [set(api.QUESTIONS), core]
    level = 0
    phase_end = 0.4 * start_left
    margin = 1.5 * spent + 20.0
    tries = 0
    while level < len(scopes) and remaining() > max(margin, phase_end) and tries < 12:
        tries += 1
        g = rng.choice(rich) if tries % 3 else rng.choice(rest)
        started = time.time()
        try:
            cand = install(program, g, scopes[level], rng, in_name, out_name)
            s, projected, _ = timed_score(cand, valset)
        except Exception:
            margin = max(margin, 1.5 * (time.time() - started) + 20.0)
            continue
        margin = max(margin, 1.5 * (time.time() - started) + 20.0)
        if projected > LIMIT:
            level += 1
            continue
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)

    trainset = rest[:300]
    probe = valset[:16]
    per = max(1.0, spent / 5.0)
    return gepa_chunks(best, trainset, valset[:16], probe, per)
