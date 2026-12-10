"""One zero-shot percentage call per question (all ten, in parallel). Each question has its own instruction, and
GEPA rewrites those instructions.

Each reply is read with the per-question parser, divided by its question sum and clipped. GEPA uses the proposer as
its reflection model and api.metric's feedback (the worst questions, unread values). It reflects on each question's
predictor in turn, so a question whose replies are far off can get its own wording without disturbing the others.
GEPA only sees calls that are recorded in the trace. Each worker thread is therefore given the caller's trace, so
the calls made in parallel are recorded as well. GEPA runs in rounds sized from the measured speed and the time
left, and the best program is handed over after every round. Without examples each call carries one image and a
one-line reply, so scoring stays far from the limit.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "GEPA rewrites the ten per-question instructions of a zero-shot one-line-percentage program from metric feedback, in time-sized rounds with a handover after each."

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
            f"'{text}' The answers were: {answers}. Volunteers often disagree, so estimate the share of volunteers "
            "who chose each answer for this particular galaxy, not only the most likely answer. Answer with exactly "
            "one line in this format, each N a whole number from 0 to 100, the numbers adding up to 100:\n"
            + api.FORMAT_LINES[question])


def read(predictor, question, image):
    try:
        return api.parse_question(api.ask(predictor, image), question)
    except Exception:
        return [api.NO_VALUE] * len(api.QUESTIONS[question])


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        lm = api.lm()
        trace = dspy.settings.trace
        questions = list(api.QUESTIONS)

        def run(q):
            with dspy.context(lm=lm, trace=trace):
                return q, read(self.ask[q], q, image)

        with ThreadPoolExecutor(max_workers=len(questions)) as ex:
            found = dict(ex.map(run, questions))
        return api.result(api.clip(api.normalise(api.values(found))))


def optimise(program):
    api.handover(program)
    best = program
    try:
        pool = api.pool()
        random.Random(53).shuffle(pool)
        n = len(pool)
        nval = min(16, max(3, n // 3))
        held = pool[:nval]
        fit = pool[nval:nval + 120]
        if not fit:
            return best
        calls = nval + 24
        rnd = 0
        while calls >= nval + 10:
            t0 = time.time()
            gepa = dspy.GEPA(metric=api.metric, reflection_lm=api.proposer_lm(), max_metric_calls=calls,
                             num_threads=16, reflection_minibatch_size=3, track_stats=False, seed=rnd)
            best = gepa.compile(best, trainset=fit, valset=held)
            api.handover(best)
            spent = max(time.time() - t0, 1.0)
            rnd += 1
            left = api.time_left()
            if left < spent * 0.5 + 40:
                break
            rate = calls / spent
            calls = int(min(400, rate * (left - 40) * 0.6))
    except Exception:
        pass
    return best
