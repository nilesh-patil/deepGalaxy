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


# --- added for variant B (by hand, before the search; nothing above this line changed) ---------------------------
import random as _b_random
import re as _b_re

# The config of the text-route round the model's stage b adapter came from (the config of round 1 of the config search (stage b's round); fields of variant B only).
CONFIG = {'image_size': None, 'processor_kwargs': {}, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0002, 'batch_size': 8, 'grad_accum': 1, 'grad_checkpoint': False, 'augment': 'flip_rot90', 'warmup_steps': 20, 'weight_decay': 0.0, 'seed': 0}


def _b_shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def _b_line(question, fractions):
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], _b_shares(question, fractions)))


def _b_ten_lines(fractions):
    return "\n".join(_b_line(q, fractions) for q in api.QUESTIONS)


def target_reply(request_text, fractions):
    """The one line each of this program's requests asks for: the question named by its answer format in the
    request, written as "<question>: <answer>=N ..." with N the volunteers' percentage, rounded to a whole number.
    A question nobody was asked for this galaxy (its fractions are None) gets equal shares (100 split evenly,
    rounded). A request that names no single question (none here) gets the ten lines of all questions in the
    same form."""
    named = [q for q in api.QUESTIONS if api.FORMAT_LINES[q] in request_text]
    if len(named) == 1:
        return _b_line(named[0], fractions)
    return _b_ten_lines(fractions)
