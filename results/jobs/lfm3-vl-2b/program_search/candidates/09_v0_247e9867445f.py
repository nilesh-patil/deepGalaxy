"""Per answer, one short call asking how many of ten Galaxy Zoo volunteers chose that answer. The value is the
expected digit over the 0-9 token probabilities, read as tens of percent, divided by its sum per question and
clipped. This is the reader of 35d33753138, the only one so far whose answers move with the galaxy.

Its answers stay near uniform, worse than the mean answer. So this file places one pool galaxy before each
question as an example: its image, then its real count of ten written as the assistant's digit. The model then
sees what a real answer for a real galaxy looks like.

The optimisation step uses dspy.LabeledFewShot to install the example on each answer's predictor. It runs a
random search over which pool galaxy to use, mostly galaxies that were asked many questions. Each choice is
scored with api.metric on held-out pool galaxies. A choice is only handed over when the measured time projects
the 300-galaxy scoring well under the limit. If examples on every predictor are too slow, they are kept only on
the first question and the yes/no questions. The zero-shot program is handed over first, so it stays the
candidate when nothing beats it.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Per-answer 'how many of ten' digit expectation with one pool galaxy (image + its real count) placed "
        "before every question; the galaxy chosen by LabeledFewShot random search on api.metric, time-guarded.")

DIGITS = [str(d) for d in range(10)]
LIMIT = 950.0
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


def instruction(question, answer):
    answers = ", ".join(f"'{nice(x)}'" for x in api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            f"Ten Galaxy Zoo volunteers were asked '{nice(question)}' with the possible answers {answers}."
            f"{context(question)} Volunteers often disagree when a galaxy is unclear, and agree when it is clear.\n"
            f"Judging from this image, how many of the ten volunteers answered '{nice(answer)}'? "
            "Reply with a single digit from 0 to 9 (9 means nine or all ten), nothing else.")


def key(question, answer):
    return question + "__" + answer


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
        self.per_answer = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a)))
                           for q, a in api.ANSWERS}

    def forward(self, image):
        found = {q: [] for q in api.QUESTIONS}
        for q, a in api.ANSWERS:
            probs = api.ask_probabilities(self.per_answer[key(q, a)], image, DIGITS, max_tokens=2)
            found[q].append(expected_fraction(probs))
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
    d[out_name] = str(count_of_ten(f))
    return d


def install(program, galaxies, scope, in_name, out_name):
    cand = program.deepcopy()
    for q, a in api.ANSWERS:
        if q not in scope:
            continue
        demos = [d for d in (make_demo(g, q, a, in_name, out_name) for g in galaxies) if d is not None]
        if not demos:
            continue
        k = key(q, a)
        got = dspy.LabeledFewShot(k=len(demos)).compile(Holder(cand.per_answer[k]), trainset=demos)
        cand.per_answer[k] = got.predictor
    return cand


def timed_score(program, devset):
    started = time.time()
    r = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)(program)
    s = float(getattr(r, "score", r))
    per = (time.time() - started) / max(1, len(devset))
    return s, per * 300.0


def answered(ex):
    return sum(1 for v in ex.fractions if v is not None)


def optimise(program):
    api.handover(program)
    first_q, first_a = api.ANSWERS[0]
    sig = program.per_answer[key(first_q, first_a)].signature
    in_name = next(iter(sig.input_fields))
    out_name = next(iter(sig.output_fields))

    pool = api.pool()
    rng = random.Random(0)
    rng.shuffle(pool)
    n = len(pool)
    nval = min(32, max(4, n // 2))
    valset, rest = pool[:nval], pool[nval:]
    if not rest:
        return program
    rich = sorted(rest[:400], key=lambda e: -answered(e))[:60]

    best = program
    try:
        best_score, _ = timed_score(program, valset)
    except Exception:
        best_score = -math.inf

    core = {q for q in api.QUESTIONS if q == api.FIRST_QUESTION or len(api.QUESTIONS[q]) == 2}
    scopes = [set(api.QUESTIONS), core]
    level = 0
    margin = 60.0
    tries = 0
    while level < len(scopes) and api.time_left() > margin and tries < 40:
        tries += 1
        g = rng.choice(rich) if tries % 3 else rng.choice(rest)
        started = time.time()
        try:
            cand = install(program, [g], scopes[level], in_name, out_name)
            s, projected = timed_score(cand, valset)
        except Exception:
            margin = max(margin, 1.5 * (time.time() - started) + 10.0)
            continue
        margin = max(margin, 1.5 * (time.time() - started) + 10.0)
        if projected > LIMIT:
            level += 1
            continue
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
