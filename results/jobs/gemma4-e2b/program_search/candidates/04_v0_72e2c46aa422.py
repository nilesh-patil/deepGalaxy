"""The stored optimised prompt, one request per galaxy, with labeled examples (pool galaxies with their vote
fractions written out in the ten-line format) placed before the question. The examples are chosen by random
search over dspy.LabeledFewShot draws, each scored with api.metric on held-out pool galaxies; every improvement
is handed over. If several images per request are refused, the scoring fails for those draws and the zero-shot
program stays the candidate."""

import random

import dspy

from search import program_api as api

IDEA = "Stored stage-d prompt plus two labeled pool examples (vote fractions written out), chosen by random search over LabeledFewShot draws on api.metric."

N_DEMOS = 2
N_DEV = 40
SAFETY = 1.6


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt()
        if prompt is None:
            prompt = api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image)))


def score_metric(gold, pred, trace=None):
    return float(api.metric(gold, pred))


def evaluate(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=score_metric, num_threads=16,
                              display_progress=False, max_errors=len(devset) + 1)
    result = evaluator(program)
    value = getattr(result, "score", result)
    if isinstance(value, (tuple, list)):
        value = value[0]
    return float(value)


def optimise(program):
    import time
    pool = [ex.with_inputs("image") for ex in api.pool()]
    rng = random.Random(0)
    rng.shuffle(pool)
    n_dev = min(N_DEV, max(4, len(pool) // 2))
    devset, trainset = pool[:n_dev], pool[n_dev:]
    # Prefer example galaxies whose answer reaches past the first question, so the examples show more lines.
    rich = [ex for ex in trainset if ex.answer and ex.answer.count("\n") >= 3] or trainset

    start = time.time()
    try:
        best_score = evaluate(program, devset)
    except Exception:
        return program
    one_eval = time.time() - start
    best = program
    api.handover(best)

    seed = 0
    while api.time_left() > SAFETY * 2.5 * one_eval + 20:
        seed += 1
        draw = list(rich)
        random.Random(seed).shuffle(draw)
        try:
            candidate = dspy.LabeledFewShot(k=N_DEMOS).compile(program.deepcopy(), trainset=draw[:N_DEMOS * 4])
            score = evaluate(candidate, devset)
        except Exception:
            continue
        if score > best_score:
            best, best_score = candidate, score
            api.handover(best)
    return best
