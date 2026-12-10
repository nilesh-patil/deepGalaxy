"""One call per galaxy, the standard ten-line format and parser, starting from the stored prompt. dspy.GEPA
rewrites the instruction text with the proposer model as its reflection model, reading api.metric's feedback
(the worst questions and unread values). GEPA is run in short rounds with a metric-call budget sized from the
measured speed, each round starting from the best program so far, which is handed over after every round."""

import random
import time

import dspy

from search import program_api as api

IDEA = ("Single call; GEPA rewrites the stored instruction from metric feedback in time-boxed rounds on the pool; "
        "best program handed over after each round.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.parse(api.ask(self.predict, image))))


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(1).shuffle(pool)
    n_val = min(24, max(4, len(pool) // 4))
    valset, trainset = pool[:n_val], pool[n_val:n_val + 200]

    t0 = time.time()
    best_score = score(program, valset)
    per_call = max((time.time() - t0) / max(len(valset), 1), 0.05)
    best = program
    api.handover(best)

    r = 0
    while api.time_left() > 90 and trainset:
        r += 1
        budget_s = min(api.time_left() - 60, 400.0)
        calls = int(budget_s / (per_call * 2.5))
        if calls < 2 * len(valset) + 10:
            break
        t_round = time.time()
        try:
            gepa = dspy.GEPA(metric=api.metric, max_metric_calls=calls, reflection_lm=api.proposer_lm(),
                             reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=r)
            candidate = gepa.compile(best.deepcopy(), trainset=trainset, valset=valset)
        except Exception:
            break
        s = score(candidate, valset)
        if s > best_score:
            best, best_score = candidate, s
            api.handover(best)
        per_call = max(per_call, (time.time() - t_round) / max(calls, 1))
    api.handover(best)
    return best
