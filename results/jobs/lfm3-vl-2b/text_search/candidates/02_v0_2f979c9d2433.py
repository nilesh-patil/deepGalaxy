"""One call per galaxy. The reply is the ten-line format of the earlier stages (whole percentages), but the line of
a question nobody was led to is left out. The adapter learns the vote fractions and, from which lines appear, the
question tree. That is the same convention as the pool's ``answer`` field.

Greedy decoding of percentages gives roughly the most likely number, digit by digit. The RMSE wants the mean of
what the model believes. Six replies are sampled at temperature 1.0 from the trained model and averaged place by
place (api.mean, over the replies that wrote that line). The average is divided per question by its sum and
clipped. Training is at image_size 256 (about a third of the native image tokens), so the 1200 s of training clock
sees more galaxies, and the vision tower is adapted too.
"""

import dspy

from search import program_api as api

IDEA = ("One call, ten-line percentages (lines of unasked questions left out), trained at 256 px with vision LoRA; "
        "read as the plain mean of 6 replies sampled at T=1 (the model's mean instead of its greedy mode).")

CONFIG = {"image_size": 256, "lora_rank": 32, "train_vision": True}

SAMPLES = 6
TEMPERATURE = 1.0


def instructions():
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            "Galaxy Zoo volunteers answered questions about its shape; a question was asked only when an earlier "
            "answer led to it. Write the percentage of volunteers who chose each answer, one line per question in "
            "the format below, each N a whole number from 0 to 100 and the numbers of a line adding up to 100. "
            "Leave out the line of a question that no volunteer was led to.\n" + lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.votes = dspy.Predict(api.GalaxyVotes.with_instructions(instructions()))

    def forward(self, image):
        replies = api.ask_samples(self.votes, image, SAMPLES, temperature=TEMPERATURE)
        parsed = [api.parse(str(r or "")) for r in (replies or [])]
        if not parsed:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        vals = api.mean(parsed)
        return api.result(api.clip(api.normalise(vals)))


def question_line(question, fractions):
    values = list(fractions[api.question_slice(question)])
    if any(v is None for v in values):
        return None
    parts = []
    for a, v in zip(api.QUESTIONS[question], values):
        parts.append(a + "=" + str(int(round(100.0 * min(1.0, max(0.0, float(v)))))))
    return question + ": " + " ".join(parts)


def target_reply(request_text, fractions):
    """The volunteers' answer in the ten-line format: for every question of api.QUESTIONS, in that order, a line
    "<question>: <answer>=N ..." with N the whole percentage of volunteers (the fraction clipped to [0, 1] and
    rounded). The line of a question nobody was asked for this galaxy (its fractions None) is left out, so the
    reply holds only the questions the volunteers were led to. The request text is not used: every request of
    this program is the same one ten-line request."""
    lines = [line for line in (question_line(q, fractions) for q in api.QUESTIONS) if line]
    return "\n".join(lines)
