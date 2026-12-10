"""Lettered multiple-choice per question, with the option order rotated across calls.

Each question is asked several times in parallel. Each time its answers are listed as lettered options (A, B, C,
...) in a different cyclic order: every rotation for questions with up to four answers, two for the six-answer
question. That makes 26 short calls per galaxy, one image each. Each call is read as the model's probabilities for
the option letters at the first written token. Each letter's probability goes to the answer listed under it, and
each call's values are divided by their sum. A question's values are the plain mean over its calls, divided by their
sum and clipped.

Earlier probability readings were near one-hot and the same for every galaxy. A small model leans towards an option
position or a word; rotating the order and averaging the calls cancels the position lean, and what remains can move
with the image. In the optimisation step, each question's wording is chosen among three hand-written variants. Each
is run on held-out pool galaxies where that question was asked, and the one with the lowest squared error is kept.
There are no examples, so every call carries one image and a two-token reply.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Lettered multiple-choice calls per question with the option order rotated across calls, letter-token probabilities plainly averaged over rotations to cancel position bias; wording per question chosen among three by held-out error."

LETTERS = "ABCDEF"
N_VARIANTS = 3

QUESTION_TEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk, or does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def shifts(question):
    k = len(api.QUESTIONS[question])
    if k <= 4:
        return list(range(k))
    return [0, k // 2]


def rotated(question, shift):
    answers = api.QUESTIONS[question]
    k = len(answers)
    return [answers[(i + shift) % k] for i in range(k)]


def key_of(question, shift):
    return f"{question}-r{shift}"


def instruction(question, shift, variant):
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    order = rotated(question, shift)
    opts = " ".join(f"{LETTERS[i]}) {a.replace('-', ' ')}" for i, a in enumerate(order))
    letters = ", ".join(LETTERS[:len(order)])
    lead = "This is an image of a galaxy from the Sloan Digital Sky Survey. "
    if variant == 1:
        return (lead + f"Look closely at the galaxy in the centre of the image. {text} Options: {opts}. Which "
                f"option best describes this galaxy? Reply with one letter ({letters}) and nothing else.")
    if variant == 2:
        return (lead + f"You are a Galaxy Zoo volunteer classifying this image. Question: {text} Options: {opts}. "
                f"Give your answer as one letter ({letters}) and nothing else.")
    return (lead + f"Galaxy Zoo volunteers were asked: '{text}' The options were: {opts}. Which option did most "
            f"volunteers choose for this galaxy? Reply with the letter of the option ({letters}) and nothing else.")


def read_call(predictor, question, shift, image):
    order = rotated(question, shift)
    letters = [LETTERS[i] for i in range(len(order))]
    try:
        probs = api.ask_probabilities(predictor, image, letters, max_tokens=2) or {}
    except Exception:
        probs = {}
    by_answer = {a: probs.get(LETTERS[i]) for i, a in enumerate(order)}
    vals = [by_answer[a] for a in api.QUESTIONS[question]]
    return api.normalise(api.values({question: vals}))


def combine(lists):
    return api.clip(api.normalise(api.mean(lists)))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {key_of(q, s): dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, s, 0)))
                    for q in api.QUESTIONS for s in shifts(q)}

    def forward(self, image):
        jobs = [(q, s) for q in api.QUESTIONS for s in shifts(q)]
        lm = api.lm()

        def run(job):
            q, s = job
            with dspy.context(lm=lm):
                return read_call(self.ask[key_of(q, s)], q, s, image)

        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            lists = list(ex.map(run, jobs))
        return api.result(combine(lists))


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


def q_error(question, variant, devset):
    """Mean squared error of one question's averaged values on pool galaxies (a missing value counted as the scorer
    counts it); used only to compare wordings."""
    sl = api.question_slice(question)
    k = len(api.QUESTIONS[question])
    preds = {s: dspy.Predict(api.GalaxyVotes.with_instructions(instruction(question, s, variant)))
             for s in shifts(question)}

    def run(e):
        lists = [read_call(preds[s], question, s, e.image) for s in shifts(question)]
        vals = combine(lists)[sl]
        gold = e.fractions[sl]
        return sum((((1.0 / k) if v is None else v) - g) ** 2 for v, g in zip(vals, gold)) / k

    errs = parallel(run, devset)
    return sum(errs) / len(errs)


def set_variant(program, question, variant):
    for s in shifts(question):
        p = program.ask[key_of(question, s)]
        p.signature = p.signature.with_instructions(instruction(question, s, variant))


def search(best):
    pool = api.pool()
    rng = random.Random(47)
    rng.shuffle(pool)
    ranked = sorted(api.QUESTIONS, key=lambda q: -sum(1 for e in pool if e.fractions[api.question_slice(q)][0] is not None))
    cost = None
    for q in ranked:
        sl = api.question_slice(q)
        asked = [e for e in pool if e.fractions[sl][0] is not None]
        dev = asked[:40]
        if len(dev) < 4:
            continue
        scores = {}
        for v in range(N_VARIANTS):
            if cost is not None and api.time_left() < cost * 1.5 + 20:
                break
            t0 = time.time()
            try:
                scores[v] = q_error(q, v, dev)
            except Exception:
                continue
            spent = time.time() - t0
            cost = spent if cost is None else max(cost * 0.8, spent)
        if 0 in scores and len(scores) > 1:
            v = min(scores, key=lambda x: scores[x])
            if v != 0:
                set_variant(best, q, v)
                api.handover(best.deepcopy())
        if cost is not None and api.time_left() < cost * N_VARIANTS + 20:
            break


def optimise(program):
    api.handover(program)
    best = program.deepcopy()
    try:
        search(best)
    except Exception:
        pass
    api.handover(best)
    return best
