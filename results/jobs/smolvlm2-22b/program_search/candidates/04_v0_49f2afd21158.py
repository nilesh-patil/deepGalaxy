"""The stage-d single call (the image, then the stored optimised prompt, the ten-line reply), read differently.
Five sampled replies (temperature 0.7, seeds set by the harness) replace the one greedy reply. Each reply is parsed
by the standard parser, clipped, and has each question's values divided by their sum. The five are then averaged
place by place. There is no optimisation step.

A small model's single greedy reply sits on round numbers (0, 50, 100). The plain mean of several sampled replies
spreads probability the way volunteers split their votes, which should lower the RMSE on ambiguous galaxies."""

import dspy

from search import program_api as api

IDEA = ("The stored stage-d prompt, but the plain mean of five sampled ten-line replies (each normalised per "
        "question) in place of one greedy reply; no optimisation step.")

SAMPLES = 5
TEMPERATURE = 0.7


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, n=SAMPLES, temperature=TEMPERATURE)
        read = [api.normalise(api.clip(api.parse(r))) for r in replies]
        if not read:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.mean(read)))
