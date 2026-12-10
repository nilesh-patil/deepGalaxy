"""One call per question. Each question is asked with its own short instruction and answered in its one-line
format, then read with api.parse_question. The question tree is walked only along the answer the reply gave the
largest value, so a galaxy needs a few calls and not ten. Questions the walk does not reach stay without a value.

Each question's predictor may hold one example: a labelled pool galaxy with that question's vote fractions
written out as whole percentages in the one-line format. The examples are chosen by a hill-climbing random
search. Each round swaps the example of two questions for another pool galaxy (or for none), scores the program
on a held-out pool slice with api.metric, and keeps the change if it helps. A change that would make scoring the
300 galaxies too slow is not kept. The best program is handed over after every improvement."""

import random
import time

import dspy

from search import program_api as api

IDEA = ("One call per question, walking the tree along the largest answer; per question an optional labelled pool "
        "galaxy as example, chosen by hill-climbing random search on a pool slice.")

OUT = list(api.GalaxyVotes.output_fields.keys())[0]
MAX_PROJECTED_S = 950.0


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{question}' with the answers {answers}. Estimate what percentage of volunteers chose each answer. "
            "Answer with exactly one line in this format, each N a whole number from 0 to 100, the numbers adding "
            "up to 100:\n" + api.FORMAT_LINES[question])


def answered(ex, question):
    vals = list(ex.fractions)[api.question_slice(question)]
    return bool(vals) and all(v is not None for v in vals)


def answer_line(ex, question):
    vals = list(ex.fractions)[api.question_slice(question)]
    parts = [f"{a}={int(round(100 * v))}" for a, v in zip(api.QUESTIONS[question], vals)]
    return f"{question}: " + " ".join(parts)


def demo(ex, question):
    return ex.copy(**{OUT: answer_line(ex, question)}).with_inputs("image")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked or q not in self.ask:
                continue
            asked.add(q)
            vals = api.parse_question(api.ask(self.ask[q], image), q)
            found[q] = vals
            read = [v for v in vals if v is not None]
            if not read:
                continue
            top = max(read)
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is not None and v == top:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def clone(program):
    p = Program()
    for q in api.QUESTIONS:
        p.ask[q].demos = list(program.ask[q].demos)
    return p


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(32, max(4, len(pool) // 3))
    devset, trainset = pool[:n_dev], pool[n_dev:]
    by_q = {q: [ex for ex in trainset if answered(ex, q)] for q in api.QUESTIONS}

    t0 = time.time()
    best = clone(program)
    best_score = score(best, devset)
    round_time = max(time.time() - t0, 1.0)
    api.handover(best)

    names = list(api.QUESTIONS)
    rng = random.Random(7)
    while api.time_left() > 2.0 * round_time + 20:
        cand = clone(best)
        for q in rng.sample(names, k=min(2, len(names))):
            options = by_q.get(q) or []
            if not options or rng.random() < 0.2:
                cand.ask[q].demos = []
            else:
                cand.ask[q].demos = [demo(rng.choice(options), q)]
        t1 = time.time()
        try:
            s = score(cand, devset)
        except Exception:
            continue
        took = max(time.time() - t1, 1.0)
        round_time = max(round_time, took)
        projected = took * 300.0 / max(len(devset), 1)
        if s > best_score and projected < MAX_PROJECTED_S:
            best, best_score = cand, s
            api.handover(best)
    api.handover(best)
    return best
