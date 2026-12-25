"""Two kinds of call per galaxy. First one capped call writes what is visible: shape, disk, arms, bar, bulge,
disturbance. Then the per-question 'how many of ten volunteers' digit reader of c2c18bf84ed0 runs, one call per
answer, with the answer on a 'choice' line and the image plus those notes on a 'notes' line. The value is the
expected digit over the 0-9 token probabilities as tens of percent, divided by its sum per question and clipped.

In 0c497b35a366 the notes helped the per-answer reader, but nothing was optimised there. In c2c18bf84ed0 GEPA
helped the per-question reader, but without notes. This file does both. GEPA, with the proposer as reflection
model, rewrites eleven instructions: the describe instruction (the notes stay capped through max_tokens) and the
ten answer instructions. It runs in time-sized chunks, and a chunk is handed over only if the projected scoring
time is under the limit.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Describe-then-digits on the per-question reader: a capped note call, then per-answer digit-expectation "
        "calls seeing image + notes; GEPA rewrites the note instruction and the ten answer instructions, time-guarded.")

DIGITS = [str(d) for d in range(10)]
LIMIT = 950.0
NOTE_TOKENS = 80

DESCRIBE = ("Describe the galaxy at the centre of this Sloan Digital Sky Survey image in at most 40 words: is it "
            "a smooth featureless blob or does it show a disk or structure; its shape (round, oval, cigar-like, or "
            "a thin edge-on streak); spiral arms and how many; a bar through the centre; how big the central bulge "
            "is; any disturbance, tidal tail or merging neighbour; or a star or image defect instead of a galaxy. "
            "Say only what you can actually see, and say when something is unclear.")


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
            f"{context(question)} Volunteers often disagree when a galaxy is unclear. An observer's notes on this "
            "galaxy are given on the 'notes' line below; use them together with the image.\n"
            "Judging from this galaxy, how many of the ten volunteers chose the answer named on the 'choice' line "
            "below? Reply with a single digit from 0 to 9 (9 means nine or all ten), nothing else.")


def signature(question):
    return (api.GalaxyVotes.with_instructions(instructions(question))
            .append("choice", dspy.InputField(desc="the answer whose number of volunteers (out of ten) to estimate"),
                    type_=str)
            .append("notes", dspy.InputField(desc="an observer's short notes on the galaxy in the image"), type_=str))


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
        self.describe = dspy.Predict(api.GalaxyVotes.with_instructions(DESCRIBE), max_tokens=NOTE_TOKENS)
        self.per_question = {q: dspy.Predict(signature(q)) for q in api.QUESTIONS}

    def forward(self, image):
        notes = (api.ask(self.describe, image) or "").strip()[:600]
        if not notes:
            notes = "none"
        found = {}
        for q, answers in api.QUESTIONS.items():
            vals = []
            for a in answers:
                probs = api.ask_probabilities(self.per_question[q], image, DIGITS, max_tokens=2,
                                              choice=nice(a), notes=notes)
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


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(6).shuffle(pool)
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
    while True:
        left = remaining()
        calls = int(0.5 * left / per)
        if first:
            calls = min(calls, 80)
        calls = min(calls, 300)
        if calls < nval + 10 or left < 90:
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
