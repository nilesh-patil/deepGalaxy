"""The stage-d single call (stored prompt, standard parser), with each question's values divided by their sum.
GEPA rewrites the instruction text, with the proposer as reflection model and the per-galaxy metric feedback
naming the worst questions. The program as written is handed over first. GEPA's result is handed over when it
finishes inside the budget."""

import random

import dspy

from search import program_api as api

IDEA = "Single ten-line call; GEPA (proposer as reflection LM, metric feedback) rewrites the stored instruction; per-question normalisation."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(0).shuffle(pool)
    train = pool[:min(32, len(pool))]
    left = api.time_left()
    budget = int(left * 0.35)
    budget = max(budget, 2 * len(train))
    budget = min(budget, 480)
    gepa = dspy.GEPA(
        metric=api.metric,
        reflection_lm=api.proposer_lm(),
        max_metric_calls=budget,
        reflection_minibatch_size=4,
        candidate_selection_strategy="pareto",
        num_threads=16,
        track_stats=False,
        seed=0,
    )
    best = gepa.compile(program, trainset=train)
    api.handover(best)
    return best
