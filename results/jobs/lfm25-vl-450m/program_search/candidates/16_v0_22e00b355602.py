"""One call per answer (all 30, in parallel), each a yes/no question about that one answer. Its value is the
expected value over the model's probabilities for the 'yes' and 'no' tokens at the first written token (yes counts
1, no counts 0). Each question's values are then divided by their sum and clipped.

Choosing among several answer words gave near one-hot, constant probabilities. A binary judgement per answer is
easier for a small model, and its yes-probability is graded by construction. Each question can be asked in one of
three hand-written wordings: will most volunteers answer this, is the answer this, will a sizeable share answer
this. The optimisation step runs each wording on held-out pool galaxies where that question was asked. It keeps,
per question, the wording with the lowest squared error, and hands over after each question. There are no examples,
so every call carries one image and short replies.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "30 yes/no calls (one per answer), share read as the expected value over yes/no token probabilities, normalised per question; per-question wording chosen among three by held-out error."

OPTIONS = ("yes", "no")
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


def instruction(question, answer, variant):
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    answers = ", ".join(api.QUESTIONS[question])
    lead = "This is an image of a galaxy from the Sloan Digital Sky Survey. "
    if variant == 1:
        return (lead + f"{text} Looking closely at the galaxy in the centre of the image, is the answer "
                f"'{answer}'? Reply with one lowercase word, yes or no.")
    if variant == 2:
        return (lead + f"Galaxy Zoo volunteers were asked: '{text}' The possible answers were: {answers}. Would a "
                f"sizeable share of the volunteers have answered '{answer}' for this galaxy? Reply with one "
                "lowercase word, yes or no.")
    return (lead + f"Galaxy Zoo volunteers were asked: '{text}' The possible answers were: {answers}. Would most "
            f"volunteers looking at this galaxy answer '{answer}'? Reply with one lowercase word, yes or no.")


def yes_share(probs):
    pairs = [(1.0 if o == "yes" else 0.0, probs.get(o)) for o in OPTIONS]
    pairs = [(v, p) for v, p in pairs if p is not None and p > 0]
    total = sum(p for _, p in pairs)
    if total <= 0:
        return api.NO_VALUE
    return sum(v * p for v, p in pairs) / total


def read_answer(predictor, image):
    try:
        probs = api.ask_probabilities(predictor, image, list(OPTIONS), max_tokens=2) or {}
    except Exception:
        return api.NO_VALUE
    return yes_share(probs)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = [dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a, 0))) for q, a in api.ANSWERS]

    def forward(self, image):
        lm = api.lm()

        def run(i):
            with dspy.context(lm=lm):
                return read_answer(self.ask[i], image)

        with ThreadPoolExecutor(max_workers=len(self.ask)) as ex:
            vals = list(ex.map(run, range(len(self.ask))))
        return api.result(api.clip(api.normalise(vals)))


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


def q_error(predictors, question, devset):
    """Mean squared error of one question's values (divided by their sum, clipped) on pool galaxies, a missing
    value counted as the scorer counts it; used only to compare wordings."""
    sl = api.question_slice(question)
    k = len(api.QUESTIONS[question])

    def run(e):
        vals = [read_answer(p, e.image) for p in predictors]
        vals = api.clip(api.normalise(api.values({question: vals})))[sl]
        gold = e.fractions[sl]
        return sum((((1.0 / k) if v is None else v) - g) ** 2 for v, g in zip(vals, gold)) / k

    errs = parallel(run, devset)
    return sum(errs) / len(errs)


def predictors_for(question, variant):
    return [dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a, variant)))
            for q, a in api.ANSWERS if q == question]


def set_variant(program, question, variant):
    for i, (q, a) in enumerate(api.ANSWERS):
        if q == question:
            program.ask[i].signature = program.ask[i].signature.with_instructions(instruction(q, a, variant))


def search(best):
    pool = api.pool()
    rng = random.Random(31)
    rng.shuffle(pool)
    cost = None
    for q in api.QUESTIONS:
        sl = api.question_slice(q)
        asked = [e for e in pool if e.fractions[sl][0] is not None]
        dev = asked[:48]
        if len(dev) < 4:
            continue
        scores = {}
        for v in range(N_VARIANTS):
            if cost is not None and api.time_left() < cost * len(api.QUESTIONS[q]) * len(dev) * 1.5 + 15:
                break
            t0 = time.time()
            try:
                scores[v] = q_error(predictors_for(q, v), q, dev)
            except Exception:
                continue
            c = (time.time() - t0) / (len(api.QUESTIONS[q]) * len(dev))
            cost = c if cost is None else max(cost * 0.8, c)
        if len(scores) > 1:
            v = min(scores, key=lambda x: scores[x])
            if v != 0 and 0 in scores:
                set_variant(best, q, v)
                api.handover(best.deepcopy())
        if cost is not None and api.time_left() < cost * 3 * len(dev) * N_VARIANTS + 15:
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
