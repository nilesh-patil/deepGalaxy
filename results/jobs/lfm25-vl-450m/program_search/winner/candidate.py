"""One call per question (all ten asked in parallel, since questions nobody was asked are not scored). Each
question's predictor holds its own labeled pool examples: a pool galaxy where that question was asked, with only
that question's vote fractions written out as one line.

The examples are chosen per question by random search on held-out pool galaxies. The search uses the question's
own squared error, so a question with a poor zero-shot reply can be fixed without hurting the others. A draw is
kept only if it beats the current choice on a first held-out set and then on both sets together. The program is
handed over after every accepted change.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Ten percentage calls per galaxy (one per question, in parallel), each question with its own labeled pool examples chosen by per-question random search on held-out pool galaxies."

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
            f"'{text}' The answers were: {answers}. Look closely at this particular galaxy and estimate what "
            "percentage of volunteers chose each answer. Answer with exactly one line in this format, each N a "
            "whole number from 0 to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question])


def answer_line(question, fractions):
    sl = api.question_slice(question)
    parts = [f"{a}={round(100 * v)}" for a, v in zip(api.QUESTIONS[question], fractions[sl])]
    return f"{question}: " + " ".join(parts)


def read(predictor, question, image):
    vals = api.parse_question(api.ask(predictor, image), question)
    return api.clip(api.normalise(api.values({question: vals})))[api.question_slice(question)]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        lm = api.lm()
        questions = list(api.QUESTIONS)

        def run(q):
            with dspy.context(lm=lm):
                try:
                    vals = api.parse_question(api.ask(self.ask[q], image), q)
                except Exception:
                    vals = [api.NO_VALUE] * len(api.QUESTIONS[q])
            return q, vals

        with ThreadPoolExecutor(max_workers=len(questions)) as ex:
            found = dict(ex.map(run, questions))
        return api.result(api.clip(api.normalise(api.values(found))))


def q_error(predictor, question, devset):
    """Mean squared error of one question on pool galaxies (a value the reply did not give counts as the
    scorer counts it); used only to compare candidate examples inside the optimisation step."""
    lm = api.lm()
    sl = api.question_slice(question)
    k = len(api.QUESTIONS[question])

    def run(e):
        with dspy.context(lm=lm):
            vals = read(predictor, question, e.image)
        gold = e.fractions[sl]
        return sum((((1.0 / k) if v is None else v) - g) ** 2 for v, g in zip(vals, gold)) / k

    with ThreadPoolExecutor(max_workers=16) as ex:
        errs = list(ex.map(run, devset))
    return sum(errs) / len(errs)


def optimise(program):
    api.handover(program)
    best = program.deepcopy()
    pool = api.pool()
    rng = random.Random(0)
    rng.shuffle(pool)

    plan = {}
    for q in api.QUESTIONS:
        sl = api.question_slice(q)
        asked = [e for e in pool if e.fractions[sl][0] is not None]
        ndev = min(16, len(asked) // 3)
        if ndev < 2:
            continue
        plan[q] = (asked[:ndev], asked[ndev:2 * ndev], asked[2 * ndev:])

    scores = {}
    t0 = time.time()
    for q, (d1, d2, rest) in plan.items():
        if api.time_left() < 60:
            break
        try:
            scores[q] = (q_error(best.ask[q], q, d1), q_error(best.ask[q], q, d2))
        except Exception:
            continue
    cost = (time.time() - t0) / max(2 * len(scores), 1)

    order = [q for q in plan if q in scores and plan[q][2]]
    i = 0
    while order:
        q = order[i % len(order)]
        k = 1 + (i // len(order)) % 2
        i += 1
        if api.time_left() < cost * (1 + k) * 3 + 20:
            break
        d1, d2, rest = plan[q]
        chosen = rng.sample(rest, min(k, len(rest)))
        cand = best.ask[q].deepcopy()
        cand.demos = [e.copy(**{OUT: answer_line(q, e.fractions)}).with_inputs("image") for e in chosen]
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
    return best
