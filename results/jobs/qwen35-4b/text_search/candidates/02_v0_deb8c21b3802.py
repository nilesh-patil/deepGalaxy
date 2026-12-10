"""One call per galaxy: the image, a short instruction and the ten format lines; the reply is the ten lines
"<question>: <answer>=N ..." in whole percentages, read with the standard parser, each question divided by its
sum and clipped. Trained on the full vote fractions written out as text, so every training pass of an image
carries all 30 numbers (dense supervision), at a 448 px image."""

import dspy

from search import program_api as api

IDEA = "Single call, ten-line percentage reply trained on the full written-out vote fractions (dense text supervision), greedy, standard parser."

CONFIG = {'image_size': 448, 'batch_size': 2, 'grad_accum': 4, 'augment': 'flip_rot90'}


def instruction_text():
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to "
            "ten questions about its shape; a follow-up question was asked only of volunteers whose earlier answer "
            "led to it. For each question, estimate what percentage of the volunteers who were asked it chose each "
            "answer. Reply with exactly these ten lines, each N a whole number from 0 to 100, the numbers of a line "
            "adding up to 100:\n" + "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = dspy.Predict(api.GalaxyVotes.with_instructions(instruction_text()))

    def forward(self, image):
        vals = api.parse(api.ask(self.ask, image))
        return api.result(api.clip(api.normalise(vals)))


def question_shares(question, fractions):
    """The volunteers' shares of one question (clipped, divided by their sum); equal shares when nobody was
    asked it (fractions None) or the shares sum to 0."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """Whatever the request, the ten lines "<question>: <answer>=N ..." in the order of api.QUESTIONS, each N the
    whole percentage (rounded) of the volunteers who chose that answer. For a question nobody was asked for this
    galaxy (fractions None) the line is still written, with equal shares (round(100 / k) for each of its k
    answers). The request text is not used."""
    lines = []
    for q, answers in api.QUESTIONS.items():
        shares = question_shares(q, fractions)
        lines.append(q + ": " + " ".join(a + "=" + str(int(round(100 * s))) for a, s in zip(answers, shares)))
    return "\n".join(lines)
