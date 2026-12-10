"""The single call of the earlier stage, with its instruction rewritten by GEPA.

One request per galaxy: the image, then the instruction, read by the standard parser. The optimisation step
starts from the stored optimised prompt. It runs dspy.GEPA on the program pool with api.metric, whose
feedback names the worst questions and the unread values. The proposer model does the reflection. The
metric-call budget is sized from the time left. The program as written is handed over first, so a stopped
step still leaves a candidate.
"""

import random

import dspy

from search import program_api as api

IDEA = "Single ten-line call; GEPA rewrites the stored prompt using api.metric feedback, budget sized to the clock."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.parse(api.ask(self.predict, image))))


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(40, max(4, len(pool) // 3))
    devset = pool[:n_dev]
    fitset = pool[n_dev:n_dev + 100]
    budget = max(20, int(api.time_left() * 0.25))
    try:
        gepa = dspy.GEPA(
            metric=api.metric,
            max_metric_calls=budget,
            reflection_lm=api.proposer_lm(),
            reflection_minibatch_size=3,
            candidate_selection_strategy="pareto",
            num_threads=16,
            track_stats=False,
        )
        best = gepa.compile(program, trainset=fitset, valset=devset)
    except Exception:
        return program
    api.handover(best)
    return best
