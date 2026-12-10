"""The single call of the earlier DSPy prompt stage, but three sampled replies of the same request (seeds set by
the harness) are parsed and averaged place by place, then each question is divided by its sum and clipped. No
optimisation step: this measures self-consistency averaging against the greedy given candidate. (Three samples
at a slightly lower temperature instead of five: five sampled replies per galaxy did not finish the short trial
in time, and a lower temperature makes long, rambling replies that run to the token limit less likely.)"""

import dspy

from search import program_api as api

IDEA = "Stored optimised single-call prompt, three sampled replies averaged per value, normalised per question."

N_SAMPLES = 3
TEMPERATURE = 0.6


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt()
        if prompt is None:
            prompt = api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, N_SAMPLES, temperature=TEMPERATURE)
        vals = api.mean([api.parse(r) for r in replies])
        return api.result(api.clip(api.normalise(vals)))
