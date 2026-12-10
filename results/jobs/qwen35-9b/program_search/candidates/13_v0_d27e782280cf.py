"""One ten-line request per galaxy, sampled three times; the values are the plain mean of the three parsed replies.

The stored prompt's single call barely beats its own constant-answer score, and the probability readouts were
biased. Averaging several sampled replies turns one overconfident split into a spread over the model's own
uncertainty. To keep three replies inside the scoring clock, the instruction asks for the ten lines at once,
with no reasoning or explanation, so each reply is short. Each reply is read by the standard parser. Values are
averaged place by place over the replies that gave one, each question is divided by its sum, then clipped.
There is no optimisation step.
"""

import dspy

from search import program_api as api

IDEA = "Fast single ten-line call (answer-only instruction), plain mean of 3 sampled replies (T=0.7), normalised and clipped; no optimisation."

N_SAMPLES = 3

INSTRUCTIONS = (
    api.SEED_INSTRUCTIONS
    + "\n\nVolunteers often disagree, most of all on small, faint or blurry galaxies, so their votes are usually "
      "spread over several answers; give one answer nearly all the votes only when the image leaves no doubt. "
      "For a follow-up question, give the split among the volunteers who were asked it.\n"
      "Reply at once with exactly these ten lines and nothing else (no reasoning, no explanation), each N a whole "
      "number from 0 to 100, the numbers of each line adding up to 100:\n"
    + "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        try:
            replies = api.ask_samples(self.predict, image, N_SAMPLES, temperature=0.7)
        except Exception:
            replies = []
        parsed = [api.parse(r or "") for r in replies]
        if not parsed:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.mean(parsed))))
