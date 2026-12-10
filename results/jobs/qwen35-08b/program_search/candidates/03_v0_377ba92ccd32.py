"""The earlier stage's single call with its stored optimised prompt, but instead of one greedy reply the
program takes five sampled replies (harness seeds 0..4) and averages them: each reply is parsed with the
standard parser and normalised per question, then the plain mean is taken place by place and clipped.
Unread values stay without a value. No optimisation step."""

import dspy

from search import program_api as api

IDEA = "Stored stage-d prompt, five sampled replies at temperature 0.9, each parsed and normalised, plain mean per value."

N_SAMPLES = 5
TEMPERATURE = 0.9


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt()
        if prompt is None:
            prompt = api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, N_SAMPLES, temperature=TEMPERATURE)
        parsed = [api.normalise(api.parse(r)) for r in replies]
        return api.result(api.clip(api.mean(parsed)))
