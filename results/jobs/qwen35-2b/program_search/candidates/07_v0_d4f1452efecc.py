"""The stored single-call prompt, sampled three times (the harness's seeds 0, 1, 2) instead of once greedily. Each
reply is parsed with the standard parser, the replies are averaged place by place (the plain mean over the
replies that gave a value), and each question is divided by its sum and clipped. There is no optimisation step,
so this measures what averaging repeated replies alone does."""

import dspy

from search import program_api as api

IDEA = "Stored single-call prompt, three sampled replies (T=0.9) averaged place by place, per-question normalised; the mean of repeats softens overconfident answers."

N_SAMPLES = 3
TEMPERATURE = 0.9


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        prompt = prompt + "\nReply with the ten lines only, with no other text."
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, N_SAMPLES, temperature=TEMPERATURE)
        parsed = [api.parse(r) for r in replies]
        if not parsed:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.mean(parsed))))
