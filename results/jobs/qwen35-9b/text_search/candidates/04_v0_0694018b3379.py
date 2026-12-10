"""This file tests whether adapting the vision encoder at higher resolution beats more steps on a frozen one.
Bars, spiral-arm count, winding and bulge shape are small features, and a frozen encoder at low resolution
may simply not pass them to the language model. It trains LoRA on the vision tower as well as the language
model, at 384 px, with gradient checkpointing and batch 4 so it fits on one L4. Fewer galaxies are seen in
the 1200 s, but each is seen at full detail.

The request is a short instruction followed by api.FORMAT_LINES, with no long stored prompt and no reasoning.
The reply is the standard ten-line format "<question>: <answer>=N ...", read by api.parse. Each question is
then divided by its sum and clipped. Decoding is greedy, one call per galaxy.
"""

import dspy

from search import program_api as api

IDEA = "Vision tower trained too (LoRA), 384px, grad checkpointing; short instruction, standard answer-named ten-line reply, one greedy call."

CONFIG = {
    "image_size": 384,
    "train_vision": True,
    "lr": 1e-4,
    "batch_size": 4,
    "grad_checkpoint": True,
}

INSTRUCTIONS = (
    "This is an SDSS galaxy image. Galaxy Zoo volunteers answered ten questions about its shape. For each "
    "question, estimate the percentage of volunteers who chose each answer. Reply with exactly these ten lines "
    "and nothing else, each N a whole number from 0 to 100, the numbers of each line adding up to 100:\n"
    + "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        try:
            text = api.ask(self.predict, image)
        except Exception:
            text = ""
        return api.result(api.clip(api.normalise(api.parse(text or ""))))


def shares_of(question, fractions):
    k = len(api.QUESTIONS[question])
    vals = list(fractions[api.question_slice(question)])
    if any(v is None for v in vals):
        return [1.0 / k] * k
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    if total <= 0:
        return [1.0 / k] * k
    return [v / total for v in vals]


def target_reply(request_text, fractions):
    """The program has one kind of request, so the target is always the ten lines of the standard format in
    the order of api.QUESTIONS: "<question>: <answer>=N <answer>=N ...". N is each answer's share of the
    question's volunteers as a whole percentage (rounded). For a question nobody was asked for this galaxy (its
    fractions are None) the line gives every answer an equal share: 100/k rounded, k being the number of its
    answers. request_text is not used."""
    return "\n".join(
        q + ": " + " ".join(a + "=" + str(int(round(100 * s)))
                            for a, s in zip(api.QUESTIONS[q], shares_of(q, fractions)))
        for q in api.QUESTIONS)
