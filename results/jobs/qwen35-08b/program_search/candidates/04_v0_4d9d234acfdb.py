"""The stored stage-d prompt in one call per galaxy, preceded by worked examples: pool galaxies with their
true vote fractions written out in the ten-line format (labelled demos), plus at most one bootstrapped demo
whose reply scored well. BootstrapFewShotWithRandomSearch picks the demo set with the best pool metric on a
held-out slice of the pool. The zero-shot program is handed over first, so a timeout keeps a valid candidate."""

import random

import dspy

from search import program_api as api

IDEA = "Stored prompt plus labelled pool examples (true vote fractions) chosen by BootstrapFewShotWithRandomSearch on the pool; standard parser."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt()
        if prompt is None:
            prompt = api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.parse(api.ask(self.predict, image))))


def optimise(program):
    api.handover(program)
    out = next(iter(api.GalaxyVotes.output_fields))
    pool = [ex.copy(**{out: ex.answer}).with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    half = len(pool) // 2
    trainset = pool[:min(half, 30)]
    valset = pool[half:half + 30]
    n_candidates = 6 if api.time_left() > 600 else 2
    optimizer = dspy.BootstrapFewShotWithRandomSearch(
        metric=api.metric,
        metric_threshold=0.85,
        max_bootstrapped_demos=1,
        max_labeled_demos=2,
        max_rounds=1,
        num_candidate_programs=n_candidates,
        num_threads=8,
    )
    best = optimizer.compile(program, trainset=trainset, valset=valset)
    api.handover(best)
    return best
