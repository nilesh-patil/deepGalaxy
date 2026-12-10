"""One greedy call per galaxy that asks for the ten-line reply (the standard format, read by the standard parser).
No example galaxies go in the request, and the instruction is short, so every training pair is short and the
1200 s of training clock covers as many galaxies as it can. The adapter is trained on the volunteers' own
percentages. A question that nobody was asked for a galaxy is trained to a bare "<question>: -" line. That line
parses to no value, so the model never learns a made-up equal split. Replies are divided per question by their
sum and clipped."""

import dspy

from search import program_api as api

IDEA = "Single call, short instruction, no examples; LoRA trained on exact ten-line percentages, '-' for questions nobody was asked."

CONFIG = {'image_size': 448, 'lora_rank': 32, 'lr': 0.0003, 'warmup_steps': 30}

INSTRUCTIONS = (
    "This is an SDSS galaxy image. Galaxy Zoo volunteers answered up to ten questions about it. For each question "
    "give the percentage of volunteers who chose each answer. Reply with exactly these ten lines, in this order, "
    "each N a whole number from 0 to 100, the numbers of one line adding up to 100. If no volunteer's earlier "
    "answers would have led to a question, write that line as '<question>: -' instead.\n"
    + "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def shares(question, fractions):
    """The volunteers' shares of one question, or None when nobody was asked it (its fractions are None)."""
    values = fractions[api.question_slice(question)]
    if any(v is None for v in values):
        return None
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    if total <= 0:
        return None
    return [v / total for v in values]


def line(question, fractions):
    s = shares(question, fractions)
    if s is None:
        return question + ": -"
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], s))


def target_reply(request_text, fractions):
    """Every request of this program asks for the ten-line reply. The target is the ten lines
    "<question>: <answer>=N ...", in the order of api.QUESTIONS, where N is the volunteers' percentage for that answer
    rounded to a whole number. A question nobody was asked for this galaxy (its fractions are None) is written
    as the bare line "<question>: -", with no numbers. The request text is not needed, since every request is
    the same."""
    return "\n".join(line(q, fractions) for q in api.QUESTIONS)
