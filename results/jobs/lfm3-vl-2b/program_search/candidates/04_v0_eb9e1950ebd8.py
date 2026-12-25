"""One request per galaxy with the stored optimised prompt (the seed instructions where none is stored), five
sampled replies (temperature 0.7, harness seeds), each parsed with the standard parser and divided by its sum per
question; the plain mean of the five, clipped. No optimisation step: it measures how much averaging sampled
replies gains over the greedy reply of the given first candidate.
"""

import dspy

from search import program_api as api

IDEA = ("Stored prompt, one request, five sampled replies parsed, normalised per question and averaged "
        "place by place; no optimisation step.")

N_SAMPLES = 5


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, n=N_SAMPLES, temperature=0.7)
        parsed = [api.normalise(api.parse(r)) for r in replies]
        return api.result(api.clip(api.mean(parsed)))
