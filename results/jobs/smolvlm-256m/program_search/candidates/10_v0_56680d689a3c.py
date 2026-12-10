"""The stored single-call prompt of the earlier stage, but each galaxy gets three sampled replies (temperature
0.7, seeds set by the harness) instead of one greedy reply. Each reply is read with the standard parser. The
values are the plain mean, place by place, over the replies that gave one. A line any reply could read is
therefore filled, and single extreme guesses are softened. Then each question is divided by its sum and clipped.
No optimisation step."""

import dspy

from search import program_api as api

IDEA = ("Stored single-call prompt, three sampled replies per galaxy averaged place by place (fills unread lines, "
        "softens extremes); per-question normalised; no optimisation step.")

N_SAMPLES = 3


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        try:
            replies = api.ask_samples(self.predict, image, n=N_SAMPLES, temperature=0.7)
        except Exception:
            replies = []
        parsed = [api.parse(t) for t in replies if isinstance(t, str)]
        vals = api.mean(parsed) if parsed else [api.NO_VALUE] * api.N_VALUES
        return api.result(api.clip(api.normalise(vals)))
