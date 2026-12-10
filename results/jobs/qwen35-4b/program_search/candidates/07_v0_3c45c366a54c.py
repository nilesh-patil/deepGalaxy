"""One request per galaxy with the seed instructions plus a strict instruction to reply with only the ten answer
lines (short replies, so several samples fit the scoring time). Three sampled replies (seeds set by the
harness) are parsed, each question divided by its sum, averaged place by place, and clipped. No optimisation
step: this measures self-consistency averaging with short replies."""

import dspy

from search import program_api as api

IDEA = "Seed instructions forced to a bare ten-line reply; three sampled replies averaged per value to soften all-or-nothing splits."

N_SAMPLES = 3
TEMPERATURE = 0.8


def prompt():
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return (api.SEED_INSTRUCTIONS + "\n\nVolunteers often disagree, so a split is rarely all-or-nothing. "
            "Reply with only these ten lines, in this order and format and nothing else (no reasoning, no "
            "explanation, no other text), each N a whole number from 0 to 100, the numbers of a line adding up "
            "to 100:\n" + lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt()))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, N_SAMPLES, temperature=TEMPERATURE)
        vals = api.mean([api.normalise(api.parse(r)) for r in replies])
        return api.result(api.clip(vals))
