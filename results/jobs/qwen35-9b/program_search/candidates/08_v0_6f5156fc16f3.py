"""Lettered menus of whole vote splits, read as an expected value, with one labelled pool galaxy per question.

Each question is one request. The instruction lists lettered options, each a complete split of the votes
("B) yes 90%, no 10%"), on the finest grid that fits in 20 letters. The reply is one letter. Each answer's value
is the expected value, over the probabilities of the option letters, of the percentage that option states for
it, turned into a fraction. A question's values are divided by their sum and clipped. Follow-ups are asked
where the parent answer's expected share is at least 5%.

Each question's predictor holds one example before the galaxy: a pool galaxy (at least 10 votes on that
question) and, as its reply, the letter of the split nearest its true vote fractions. The examples show the
model how split real votes are. The optimisation step hands over the program without examples. It then draws
example sets, places them through dspy.LabeledFewShot and scores them with dspy.Evaluate and api.metric on
held-out pool galaxies. It keeps the best whose measured latency, scaled to 300 galaxies, stays well inside the
scoring limit, and hands it over.
"""

import math
import random
import string
import time

import dspy

from search import program_api as api

IDEA = "Per-question menu of whole vote splits read as expected value over letter probabilities, plus one labelled pool example per question (nearest-split letter), LabeledFewShot random search."

OUT = next(iter(api.GalaxyVotes.output_fields))
LETTERS = string.ascii_uppercase
MAX_OPTIONS = min(20, api.MAX_TOP_LOGPROBS)
FOLLOW_SHARE = 0.05
MIN_VOTES = 10
SCORING_CAP = 900.0

DESCRIBE = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy (completely round, in between, or cigar-shaped)?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "merging": "Is the galaxy merging with another galaxy or disturbed (tidal tails, debris)?",
}


def find_parents():
    found = {}
    for (q, a), follow in api.FOLLOW_UP.items():
        for f in follow:
            found.setdefault(f, []).append((q, a))
    return found


PARENTS = find_parents()


def compositions(total, k):
    if k == 1:
        return [(total,)]
    out = []
    for first in range(total, -1, -1):
        for rest in compositions(total - first, k - 1):
            out.append((first,) + rest)
    return out


def splits(k):
    units = 1
    for u in range(1, 11):
        if math.comb(u + k - 1, k - 1) <= MAX_OPTIONS:
            units = u
    return [tuple(round(100 * n / units) for n in c) for c in compositions(units, k)]


SPLITS = {q: splits(len(a)) for q, a in api.QUESTIONS.items()}


def condition(question):
    if question not in PARENTS:
        return ""
    led = "; or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
    return (f"This question was only put to volunteers who had answered {led}. "
            "Think only of those volunteers.\n")


def menu(question):
    answers = api.QUESTIONS[question]
    lines = []
    for i, s in enumerate(SPLITS[question]):
        parts = [f"{a} {p}%" for a, p in zip(answers, s) if p > 0]
        lines.append(f"{LETTERS[i]}) " + ", ".join(parts))
    return "\n".join(lines)


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Many Galaxy Zoo volunteers looked at "
            f"it and answered the question '{question}': {DESCRIBE.get(question, question)} "
            f"The possible answers were: {answers}.\n"
            + condition(question) +
            "Volunteers often disagree, especially on small, faint or blurry galaxies, so the votes are usually "
            "split between answers. Which of these splits is closest to how the volunteers' votes were divided? "
            "(Answers not listed in an option got no votes in it.)\n"
            + menu(question) +
            "\nReply with the letter only.")


def probabilities(reply, options):
    probs = reply
    if isinstance(reply, dict) and isinstance(reply.get("probabilities"), dict):
        probs = reply["probabilities"]
    if not isinstance(probs, dict):
        return [None] * len(options)
    out = []
    for o in options:
        p = probs.get(o)
        out.append(float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else None)
    return out


def follow_ups(question, vals):
    total = sum(v for v in vals if v is not None)
    out = []
    for a, v in zip(api.QUESTIONS[question], vals):
        if v is None or total <= 0 or v >= FOLLOW_SHARE * total:
            out += list(api.FOLLOW_UP.get((question, a), ()))
    return out


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        k = len(api.QUESTIONS[question])
        opts = SPLITS[question]
        letters = list(LETTERS[:len(opts)])
        try:
            reply = api.ask_probabilities(self.ask[question], image, letters, max_tokens=4)
        except Exception:
            return [None] * k
        seen = [(p, s) for p, s in zip(probabilities(reply, letters), opts) if p is not None]
        if not seen:
            return [None] * k
        # expected value of each answer's stated percentage over the option-letter probabilities, as a fraction
        return [sum(p * s[j] / 100 for p, s in seen) for j in range(k)]

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked or q not in self.ask:
                continue
            asked.add(q)
            vals = self.read(q, image)
            found[q] = vals
            todo += [f for f in follow_ups(q, vals) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


class Holder(dspy.Module):
    """One predictor in a module of its own, so LabeledFewShot fills that predictor alone."""

    def __init__(self, predictor=None):
        super().__init__()
        self.predict = predictor if predictor is not None else dspy.Predict(api.GalaxyVotes)

    def forward(self, image):
        return self.predict(image=image)


def usable(ex, question):
    fr = ex.fractions[api.question_slice(question)]
    if any(v is None for v in fr):
        return False
    votes = getattr(ex, "votes", None) or {}
    return (votes.get(question) or 0) >= MIN_VOTES


def nearest_letter(ex, question):
    fr = ex.fractions[api.question_slice(question)]
    best_i, best_d = 0, None
    for i, s in enumerate(SPLITS[question]):
        d = sum((100 * f - p) ** 2 for f, p in zip(fr, s))
        if best_d is None or d < best_d:
            best_i, best_d = i, d
    return LETTERS[best_i]


def demo(ex, question):
    return dspy.Example(image=ex.image, galaxy_id=ex.galaxy_id,
                        **{OUT: nearest_letter(ex, question)}).with_inputs("image")


def place(program, question, ex):
    held = dspy.LabeledFewShot(k=1).compile(Holder(program.ask[question]), trainset=[demo(ex, question)])
    program.ask[question] = held.predict


def score_of(res):
    s = getattr(res, "score", res)
    try:
        return float(s)
    except Exception:
        return float("-inf")


def optimise(program):
    api.handover(program)
    pool = api.pool()
    rng = random.Random(0)
    rng.shuffle(pool)
    n_dev = min(32, max(4, len(pool) // 2))
    devset = [ex.with_inputs("image") for ex in pool[:n_dev]]
    rest = pool[n_dev:]
    by_q = {q: [ex for ex in rest if usable(ex, q)] for q in api.QUESTIONS}

    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    start = time.time()
    best, best_score = program, score_of(evaluate(program))
    last = time.time() - start
    tries = 0
    while tries < 15 and api.time_left() > 2.5 * last + 30:
        tries += 1
        try:
            cand = Program()
            for q in api.QUESTIONS:
                if by_q[q]:
                    place(cand, q, rng.choice(by_q[q]))
            start = time.time()
            s = score_of(evaluate(cand))
            took = time.time() - start
        except Exception:
            continue
        last = max(last, took)
        if took * 300 / len(devset) > SCORING_CAP:
            continue
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
