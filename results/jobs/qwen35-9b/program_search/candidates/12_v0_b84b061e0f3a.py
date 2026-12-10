"""One cheap call per question (digit count for yes/no, an even-first split menu otherwise) with two
contrasting labelled pool galaxies per question as examples.

Readout as in a plain probability program. A yes/no question asks for one digit, how many of 9 volunteers
chose the first answer; digit d states the split d/9 and (9-d)/9. Other questions list lettered vote splits,
the even splits first. Values are the expected split over the option-token probabilities. Each question's
values are divided by their sum and clipped. The tree is walked, and a follow-up is asked where the parent
answer's share is at least 10%.

Each question's predictor holds two examples before the galaxy: pool galaxies with at least 10 votes on that
question, one where the first answer won and one where it lost. The reply of each is its true vote split in
the same form: the digit of 9 nearest its first-answer share, or the letter of the nearest listed split. The
examples show the model what real, split votes look like for that question. The optimisation step hands over
the program without examples. It then draws example sets and places them with dspy.LabeledFewShot. It scores
each with dspy.Evaluate and api.metric on held-out pool galaxies, and hands over a set only if it beats the
best so far and its measured latency, scaled to 300 galaxies, stays well inside the scoring limit.
"""

import math
import random
import string
import time

import dspy

from search import program_api as api

IDEA = "One call per question (digit count / even-first split menu, expected value over option tokens) + two contrasting labelled pool galaxies per question in the same reply form; LabeledFewShot random search with latency guard."

OUT = next(iter(api.GalaxyVotes.output_fields))
LETTERS = string.ascii_uppercase
DIGITS = [str(d) for d in range(10)]
OF = 9
MAX_OPTIONS = min(20, api.MAX_TOP_LOGPROBS)
FOLLOW_SHARE = 0.1
MIN_VOTES = 10
SCORING_CAP = 750.0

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

SIG = api.GalaxyVotes.append("reply_with", dspy.InputField(desc="the form of the reply"), type_=str)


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
        if math.comb(u + k - 1, k - 1) <= MAX_OPTIONS + 1:
            units = u
    comps = compositions(units, k)
    order = sorted(range(len(comps)), key=lambda i: (max(comps[i]), i))
    return [tuple(round(100 * n / units) for n in comps[i]) for i in order][:MAX_OPTIONS]


SPLITS = {q: splits(len(a)) for q, a in api.QUESTIONS.items() if len(a) > 2}


def options_of(question):
    if len(api.QUESTIONS[question]) == 2:
        return list(DIGITS)
    return list(LETTERS[:len(SPLITS[question])])


def shares_of(question):
    if len(api.QUESTIONS[question]) == 2:
        return [(d / OF, (OF - d) / OF) for d in range(len(DIGITS))]
    return [tuple(p / 100 for p in s) for s in SPLITS[question]]


def reply_form(question):
    answers = api.QUESTIONS[question]
    if len(answers) == 2:
        return ("one digit from 0 to 9 and nothing else: picture 9 of those volunteers chosen at random; how many "
                f"of the 9 answered '{answers[0]}' (the others answered '{answers[1]}')?")
    lines = []
    for i, s in enumerate(SPLITS[question]):
        parts = [f"{a} {p}%" for a, p in zip(answers, s) if p > 0]
        lines.append(f"{LETTERS[i]}) " + ", ".join(parts))
    return ("the letter of the split closest to how the votes were divided, and nothing else (answers not listed "
            "in a split got no votes in it):\n" + "\n".join(lines))


FORMAT = {q: reply_form(q) for q in api.QUESTIONS}


def condition(question):
    if question not in PARENTS:
        return ""
    led = "; or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
    return (f"This question was only put to volunteers who had answered {led}. "
            "Think only of those volunteers.\n")


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Many Galaxy Zoo volunteers looked at "
            f"it and answered the question '{question}': {DESCRIBE.get(question, question)} "
            f"The possible answers were: {answers}.\n"
            + condition(question) +
            "Volunteers often disagree, especially on small, faint or blurry galaxies, so the votes are usually "
            "split between answers. Reply exactly in the form given under reply_with.")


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
        self.ask = {q: dspy.Predict(SIG.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        k = len(api.QUESTIONS[question])
        opts = options_of(question)
        try:
            reply = api.ask_probabilities(self.ask[question], image, opts, max_tokens=2,
                                          reply_with=FORMAT[question])
        except Exception:
            return [None] * k
        seen = [(p, s) for p, s in zip(probabilities(reply, opts), shares_of(question)) if p is not None and p > 0]
        total = sum(p for p, _ in seen)
        if total <= 0:
            return [None] * k
        # expected split over the option-token probabilities
        return [sum(p * s[j] for p, s in seen) / total for j in range(k)]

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
        self.predict = predictor if predictor is not None else dspy.Predict(SIG)

    def forward(self, image):
        return self.predict(image=image)


def usable(ex, question):
    fr = ex.fractions[api.question_slice(question)]
    if any(v is None for v in fr):
        return False
    votes = getattr(ex, "votes", None) or {}
    return (votes.get(question) or 0) >= MIN_VOTES


def true_reply(ex, question):
    """The example galaxy's true vote split written in the question's reply form."""
    fr = ex.fractions[api.question_slice(question)]
    if len(fr) == 2:
        return DIGITS[min(OF, max(0, round(OF * fr[0])))]
    best_i, best_d = 0, None
    for i, s in enumerate(SPLITS[question]):
        d = sum((100 * f - p) ** 2 for f, p in zip(fr, s))
        if best_d is None or d < best_d:
            best_i, best_d = i, d
    return LETTERS[best_i]


def demo(ex, question):
    return dspy.Example(image=ex.image, galaxy_id=ex.galaxy_id, reply_with=FORMAT[question],
                        **{OUT: true_reply(ex, question)}).with_inputs("image", "reply_with")


def place(program, question, exs):
    held = dspy.LabeledFewShot(k=len(exs)).compile(Holder(program.ask[question]),
                                                   trainset=[demo(e, question) for e in exs])
    program.ask[question] = held.predict


def draw(rng, high, low):
    if high and low:
        return [rng.choice(high), rng.choice(low)]
    both = high or low
    if len(both) >= 2:
        return rng.sample(both, 2)
    return list(both)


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
    n_dev = min(24, max(4, len(pool) // 2))
    devset = [ex.with_inputs("image") for ex in pool[:n_dev]]
    rest = pool[n_dev:]
    sides = {}
    for q in api.QUESTIONS:
        ok = [ex for ex in rest if usable(ex, q)]
        high = [ex for ex in ok if ex.fractions[api.question_slice(q)][0] >= 0.5]
        low = [ex for ex in ok if ex.fractions[api.question_slice(q)][0] < 0.5]
        sides[q] = (high, low)

    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    start = time.time()
    try:
        best, best_score = program, score_of(evaluate(program))
    except Exception:
        return program
    last = time.time() - start
    tries = 0
    while tries < 14 and api.time_left() > 2.5 * last + 30:
        tries += 1
        try:
            cand = Program()
            for q in api.QUESTIONS:
                exs = draw(rng, *sides[q])
                if exs:
                    place(cand, q, exs)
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
