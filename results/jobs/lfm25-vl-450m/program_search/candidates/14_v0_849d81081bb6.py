"""One short call per question (all ten, in parallel), reading the probabilities of the answer words at the first
written token. Each question's values are divided by their sum and clipped.

Zero-shot, those probabilities were nearly one-hot and the same for every galaxy. Here each question's predictor
holds one or two labeled pool galaxies as examples, each answered with the word most of its volunteers chose. With
two, their majority answers differ, so the model sees contrasting cases before the galaxy. The examples are chosen
per question by random search on that question's own squared error on held-out pool galaxies. A draw is kept only
if it beats the current choice on one held-out set and then on both together. Every accepted change is handed
over. At most two examples per question keep the scoring time in bounds.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Ten one-word calls read as answer-token probabilities, each question with 1-2 contrasting labeled examples (majority answer words) chosen by per-question random search."

OUT = next(iter(api.GalaxyVotes.output_fields))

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


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{text}' The possible answers are: {answers}. Look closely at this particular galaxy and reply with "
            "the answer most volunteers chose, written exactly as listed, and nothing else.")


def read_question(predictor, question, image):
    options = list(api.QUESTIONS[question])
    try:
        probs = api.ask_probabilities(predictor, image, options, max_tokens=4) or {}
    except Exception:
        return [api.NO_VALUE] * len(options)
    return [probs.get(a) for a in options]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        lm = api.lm()
        questions = list(api.QUESTIONS)

        def run(q):
            with dspy.context(lm=lm):
                return q, read_question(self.ask[q], q, image)

        with ThreadPoolExecutor(max_workers=len(questions)) as ex:
            found = dict(ex.map(run, questions))
        return api.result(api.clip(api.normalise(api.values(found))))


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


def majority(e, question):
    fr = e.fractions[api.question_slice(question)]
    i = max(range(len(fr)), key=lambda j: fr[j])
    return api.QUESTIONS[question][i], fr[i]


def q_error(predictor, question, devset):
    """Mean squared error of one question on pool galaxies, a missing value counted as the scorer counts it; used
    only to compare candidate examples."""
    sl = api.question_slice(question)
    k = len(api.QUESTIONS[question])

    def run(e):
        vals = read_question(predictor, question, e.image)
        vals = api.clip(api.normalise(api.values({question: vals})))[sl]
        gold = e.fractions[sl]
        return sum((((1.0 / k) if v is None else v) - g) ** 2 for v, g in zip(vals, gold)) / k

    errs = parallel(run, devset)
    return sum(errs) / len(errs)


def search(best):
    pool = api.pool()
    rng = random.Random(23)
    rng.shuffle(pool)

    plan = {}
    for q in api.QUESTIONS:
        sl = api.question_slice(q)
        asked = [e for e in pool if e.fractions[sl][0] is not None]
        m = min(14, len(asked) // 3)
        if m < 2:
            continue
        d1, d2, rest = asked[:m], asked[m:2 * m], asked[2 * m:]
        groups = {}
        for e in rest:
            a, f = majority(e, q)
            if f >= 0.5:
                groups.setdefault(a, []).append(e)
        if groups:
            plan[q] = (d1, d2, groups)

    scores = {}
    t0 = time.time()
    for q, (d1, d2, _) in plan.items():
        if api.time_left() < 40:
            break
        scores[q] = (q_error(best.ask[q], q, d1), q_error(best.ask[q], q, d2))
    cost = max((time.time() - t0) / max(2 * len(scores), 1), 0.5)

    order = [q for q in plan if q in scores]
    i = 0
    while order and i < 10000:
        q = order[i % len(order)]
        rnd = i // len(order)
        i += 1
        d1, d2, groups = plan[q]
        k = 2 if (rnd % 3 != 1 and len(groups) >= 2) else 1
        if api.time_left() < cost * (1 + k) * 3 + 20:
            break
        answers = rng.sample(sorted(groups), k)
        chosen = [rng.choice(groups[a]) for a in answers]
        cand = best.ask[q].deepcopy()
        cand.demos = [e.copy(**{OUT: majority(e, q)[0]}).with_inputs("image") for e in chosen]
        try:
            s1 = q_error(cand, q, d1)
            if s1 >= scores[q][0]:
                continue
            if api.time_left() < cost * (1 + k) * 1.5 + 10:
                break
            s2 = q_error(cand, q, d2)
        except Exception:
            continue
        if s1 + s2 < scores[q][0] + scores[q][1]:
            scores[q] = (s1, s2)
            best.ask[q] = cand
            api.handover(best.deepcopy())


def optimise(program):
    api.handover(program)
    best = program.deepcopy()
    try:
        search(best)
    except Exception:
        pass
    api.handover(best)
    return best
