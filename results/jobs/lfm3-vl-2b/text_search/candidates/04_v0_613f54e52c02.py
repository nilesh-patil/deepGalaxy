"""One call per galaxy, the ten-line percentages written greedily, with the line of a question nobody was led to
left out (the pool's ``answer`` convention), so the adapter learns the tree as well as the fractions. The values
are read with the standard parser, divided per question by their sum and clipped.

This is the config direction, against candidate 1 (256 px, rank 32, sampled mean). The image stays at its native
424 px so faint arms and bars keep their pixels, and the LoRA has rank 64 on all layers, vision tower included.
Gradient checkpointing with batch 4 × accumulation 2 keeps the longer requests within 24 GB. Scoring is a single
greedy call per galaxy, the cheapest program there is.
"""

import dspy

from search import program_api as api

IDEA = ("One greedy call, ten-line percentages (unasked lines left out); native resolution, rank-64 LoRA on all "
        "layers incl. vision, grad checkpointing, batch 4x2: the capacity/resolution end of the config space.")

CONFIG = {"lora_rank": 64, "train_vision": True, "batch_size": 4, "grad_accum": 2, "grad_checkpoint": True}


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
        vals = api.parse(str(api.ask(self.votes, image) or ""))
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
