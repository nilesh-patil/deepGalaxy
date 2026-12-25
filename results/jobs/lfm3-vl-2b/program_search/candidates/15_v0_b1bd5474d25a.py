"""Per answer, one short call asking how many of ten Galaxy Zoo volunteers chose that answer. The value is the
expected digit over the 0-9 token probabilities as tens of percent, divided by its sum per question and clipped.

In 247e9867445f one example galaxy per answer improved the plain reader, but a single example shows only one
level. Here every answer's predictor gets two pool galaxies: one where few volunteers chose that answer and one
where many did, each with its real count of ten as the assistant's digit. The model sees both ends of the scale
for that answer on real images. For each try, a small random set of pool galaxies is drawn, and for every answer
the galaxies in it with the lowest and the highest fraction become its two examples.

dspy.LabeledFewShot installs them. Each try is scored with api.metric on held-out pool galaxies, and the best
beating the zero-shot program is handed over if its projected scoring time is under the limit. If two examples
are too slow, the search continues with one example per answer.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Per-answer 'how many of ten' digit expectation with two contrasting pool galaxies (low and high real count) "
        "as examples before each answer; sets chosen by LabeledFewShot random search on api.metric, time-guarded.")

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
            f"{context(question)} Volunteers often disagree when a galaxy is unclear, and agree when it is clear. "
            "Compare this galaxy with any galaxies shown before it and their real counts.\n"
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


def value_of(ex, question, answer):
    v = ex.fractions[INDEX[(question, answer)]]
    return float(v) if isinstance(v, (int, float)) else None


def count_of_ten(f):
    return min(9, int(10.0 * f + 0.5))


def make_demo(ex, question, answer, in_name, out_name):
    f = value_of(ex, question, answer)
    if f is None:
        return None
    d = ex.copy()
    d[in_name] = ex.image
    d[out_name] = str(count_of_ten(f))
    return d


def contrast(galaxies, question, answer):
    have = [(value_of(g, question, answer), i, g) for i, g in enumerate(galaxies)]
    have = [h for h in have if h[0] is not None]
    if not have:
        return []
    low = min(have, key=lambda h: (h[0], h[1]))
    high = max(have, key=lambda h: (h[0], -h[1]))
    if low[1] == high[1]:
        return [low[2]]
    return [low[2], high[2]]


def single(galaxies, question, answer, rng):
    have = [g for g in galaxies if value_of(g, question, answer) is not None]
    return [rng.choice(have)] if have else []


def install(program, picks, in_name, out_name):
    cand = program.deepcopy()
    for q, a in api.ANSWERS:
        chosen = picks.get((q, a)) or []
        demos = [d for d in (make_demo(g, q, a, in_name, out_name) for g in chosen) if d is not None]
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
    rng = random.Random(7)
    rng.shuffle(pool)
    n = len(pool)
    nval = min(32, max(4, n // 2))
    valset, rest = pool[:nval], pool[nval:]
    if len(rest) < 2:
        return program
    rich = sorted(rest[:400], key=lambda e: -answered(e))[:80]
    plain = rest[:400]

    best = program
    try:
        best_score, _ = timed_score(program, valset)
    except Exception:
        best_score = -math.inf

    mode = "pair"
    margin = 60.0
    tries = 0
    while api.time_left() > margin and tries < 40:
        tries += 1
        half = min(4, len(rich))
        subset = rng.sample(rich, half) + rng.sample(plain, min(4, len(plain)))
        picks = {}
        for q, a in api.ANSWERS:
            picks[(q, a)] = contrast(subset, q, a) if mode == "pair" else single(subset, q, a, rng)
        started = time.time()
        try:
            cand = install(program, picks, in_name, out_name)
            s, projected = timed_score(cand, valset)
        except Exception:
            margin = max(margin, 1.5 * (time.time() - started) + 10.0)
            continue
        margin = max(margin, 1.5 * (time.time() - started) + 10.0)
        if projected > LIMIT:
            if mode == "pair":
                mode = "single"
                continue
            break
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
