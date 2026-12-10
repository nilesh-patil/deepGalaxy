"""The single call of the earlier DSPy prompt stage, told to reply with only the ten answer lines, plus one or two
pool galaxies with their vote fractions written out (the pool's ``answer`` field) as examples before the question.
The examples are chosen by a random search over LabeledFewShot draws, each scored with ``api.metric`` on a
held-out slice of the pool. The zero-shot program is handed over first. A drawn example set is only kept if it
beats the best so far and its measured speed, projected to the 300 scored galaxies, stays safely under the
scoring limit (example images make each request longer)."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single call (stored prompt, bare ten-line reply) plus 1-2 pool galaxies with their vote fractions as examples, chosen by LabeledFewShot random search on a pool hold-out."

IN_FIELD = next(iter(api.GalaxyVotes.input_fields))
OUT_FIELD = next(iter(api.GalaxyVotes.output_fields))
THREADS = 16
N_SCORED = 300
SCORING_LIMIT = 900.0  # seconds the projected scoring may take, a margin under the harness's limit


def prompt():
    base = api.stored_prompt() or api.SEED_INSTRUCTIONS
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return (base + "\n\nReply with only the answer lines, one line per question, in this format and nothing "
            "else (no reasoning, no explanation), each N a whole number from 0 to 100:\n" + lines)


def as_demo(example):
    extra = {}
    if OUT_FIELD != "answer":
        extra[OUT_FIELD] = example.answer
    if IN_FIELD != "image":
        extra[IN_FIELD] = example.image
    return example.copy(**extra) if extra else example


def batches(n):
    return -(-n // THREADS)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt()))

    def forward(self, image):
        return api.result(api.clip(api.parse(api.ask(self.predict, image))))


def optimise(program):
    api.handover(program)
    pool = [as_demo(ex) for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_val = min(32, max(4, len(pool) // 4))
    valset, trainset = pool[:n_val], pool[n_val:]
    evaluate = dspy.Evaluate(devset=valset, metric=api.metric, num_threads=THREADS, display_progress=False)

    def run(candidate):
        start = time.time()
        res = evaluate(candidate)
        return float(getattr(res, "score", res)), time.time() - start

    best = program
    best_score, took = run(program)
    trial = 0
    while api.time_left() > 1.5 * took + 20 and len(trainset) >= 2:
        trial += 1
        k = 2 if trial % 2 else 1
        demos = random.Random(trial).sample(trainset, k)
        candidate = dspy.LabeledFewShot(k=k).compile(program, trainset=demos)
        score, took = run(candidate)
        projected = took * batches(N_SCORED) / batches(len(valset))
        if score > best_score and projected < SCORING_LIMIT:
            best, best_score = candidate, score
            api.handover(best)
    return best
