"""The given first candidate of every model: the single call of the earlier DSPy prompt stage (stage d).

One request per galaxy (the image, then the model's stored optimised prompt, ``results/jobs/<job>/prompts/d.txt``,
handed in by the harness), the standard parser, no optimisation step. It measures the earlier stage inside this
harness.
"""

import dspy

from search import program_api as api

IDEA = "The earlier DSPy prompt stage as it was: one call with the stored optimised prompt, the standard parser, no optimisation step."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt()
        if prompt is None:
            raise RuntimeError("the harness handed no stored prompt for this model")
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image)))
