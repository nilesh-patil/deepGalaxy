"""One call per question, asked only where the tree reaches it (every answer not ruled out is followed),
written percentages read with the per-question parser. The optimisation step runs dspy.GEPA with the
proposer as reflection model on the program pool, in chunks sized from a measured rollout time; each chunk
starts from the last best program and hands its result over, so a stop at the clock loses at most one chunk.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Tree walk, one written-percentage call per question; GEPA rewrites the ten per-question instructions "
        "from the metric's feedback, in time-sized chunks, handing over after each.")


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{question}' with the answers {answers}. Volunteers often disagree, so estimate what percentage of "
            "volunteers chose each answer rather than picking one. Answer with exactly one line in this format, "
            "each N a whole number from 0 to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question])


def predictor_name(question):
    return "q_" + question.replace("-", "_")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        for q in api.QUESTIONS:
            setattr(self, predictor_name(q), dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))))

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = api.parse_question(api.ask(getattr(self, predictor_name(q)), image), q)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def remaining():
    left = api.time_left()
    return 600.0 if math.isinf(left) else left


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(0).shuffle(pool)
    n = len(pool)
    nval = min(24, max(2, n // 3))
    valset = pool[:nval]
    trainset = pool[nval:nval + 300]
    if not trainset:
        return program

    probe = trainset[:16]
    per = 2.0
    try:
        t0 = time.time()
        dspy.Evaluate(devset=probe, metric=api.metric, num_threads=16, display_progress=False)(program)
        per = max((time.time() - t0) / max(1, len(probe)), 0.05)
    except Exception:
        pass

    best = program
    while True:
        left = remaining()
        calls = int(0.3 * left / per)
        if calls < nval + 15 or left < 60:
            break
        calls = min(calls, 800)
        try:
            gepa = dspy.GEPA(metric=api.metric, max_metric_calls=calls, reflection_lm=api.proposer_lm(),
                             reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=0)
            started = time.time()
            best = gepa.compile(best, trainset=trainset, valset=valset)
            api.handover(best)
            per = max(per, (time.time() - started) / max(1, calls))
        except Exception:
            break
    return best
