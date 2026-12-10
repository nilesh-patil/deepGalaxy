"""One cheap call per question (digit count for yes/no, an even-first split menu for the rest); GEPA rewrites
the ten per-question instructions.

Readout: each question is one request, the image, then the instruction, then a reply_with field.
* A yes/no question asks how many of 9 volunteers chose the first answer, as one digit; digit d states the
  split d/9 and (9-d)/9.
* A question with three or more answers lists lettered vote splits. The list starts with the even splits and
  ends with the one-sided ones, so the model's habit of picking the first letter does not push it to
  extremes.
Values are the expected split over the probabilities of the option tokens that have one. Each question's
values are divided by their sum and clipped. The tree is walked, and a follow-up is asked where the parent
answer's share is at least 10%.

The reply form lives in an input field, not in the instruction, so GEPA's rewrites cannot break the readout.
The optimisation step hands over the program as written. It times one evaluation on pool galaxies, sizes a
dspy.GEPA metric-call budget from that latency, and runs GEPA with api.metric and api.proposer_lm(). It then
hands over GEPA's program only if it scores at least as well on the held-out pool galaxies and its measured
latency, scaled to 300 galaxies, stays well inside the scoring limit.
"""

import math
import random
import string
import time

import dspy

from search import program_api as api

IDEA = "One call per question (digit count for yes/no, even-first split menu otherwise, expected value over option tokens); GEPA rewrites the 10 instructions, reply form fixed in an input field; latency-checked handover."

LETTERS = string.ascii_uppercase
DIGITS = [str(d) for d in range(10)]
OF = 9
MAX_OPTIONS = min(20, api.MAX_TOP_LOGPROBS)
FOLLOW_SHARE = 0.1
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


def score_of(res):
    s = getattr(res, "score", res)
    try:
        return float(s)
    except Exception:
        return float("-inf")


def timed(evaluate, prog):
    start = time.time()
    s = score_of(evaluate(prog))
    return s, time.time() - start


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(16, max(4, len(pool) // 3))
    devset = pool[:n_dev]
    fitset = pool[n_dev:n_dev + 200]
    if not fitset:
        return program
    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    try:
        base, latency = timed(evaluate, program)
    except Exception:
        return program
    latency = max(1.0, latency)

    minibatch = 4
    per_iteration = 2.5 * latency + 40
    iterations = int((0.75 * api.time_left() - 2 * latency) / per_iteration)
    if iterations < 2:
        return program
    budget = n_dev + iterations * (2 * minibatch + n_dev // 2)
    try:
        gepa = dspy.GEPA(
            metric=api.metric,
            max_metric_calls=budget,
            reflection_lm=api.proposer_lm(),
            reflection_minibatch_size=minibatch,
            candidate_selection_strategy="pareto",
            num_threads=16,
            track_stats=False,
        )
        best = gepa.compile(program, trainset=fitset, valset=devset)
    except Exception:
        return program
    if best is None or api.time_left() < 1.5 * latency + 10:
        return program
    try:
        s, took = timed(evaluate, best)
    except Exception:
        return program
    if s >= base and took * 300 / len(devset) <= SCORING_CAP:
        api.handover(best)
        return best
    return program
