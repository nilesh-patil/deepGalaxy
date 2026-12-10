"""The stored optimised prompt of the earlier stage, one request per galaxy, three sampled replies (harness
seeds) parsed with the standard parser and averaged place by place, then each question divided by its sum.
No optimisation step. Fewer samples at a lower temperature than before so replies stay short (the ten-line
format ends instead of running on to the token limit) and the program fits the time limit."""

import dspy

from search import program_api as api

IDEA = "Stored stage-d prompt, three sampled replies at temperature 0.7 averaged place by place, each question normalised."

N_SAMPLES = 3
TEMPERATURE = 0.7


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt()
        if prompt is None:
            prompt = api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, N_SAMPLES, temperature=TEMPERATURE)
        parsed = [api.parse(r) for r in replies if r]
        if not parsed:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.mean(parsed))))
