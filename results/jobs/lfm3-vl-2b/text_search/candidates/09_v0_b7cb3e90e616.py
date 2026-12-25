"""One call per galaxy, the ten-line percentages written greedily, read with the standard parser, divided per
question by their sum and clipped. Every reply holds all ten lines in api.QUESTIONS order. A question nobody was
asked for a training galaxy gets equal shares; such cells are never scored, so nothing is left unread.

a949be4cdc6a (0.2558, the best so far) ran 896 optimiser steps of 4 x 2 at native 424 px. In its 1200 s it saw only
about 7,000 of the 20,000 training galaxies. Its result sits only 0.023 below the plain mean, which points at too
little learning, not too little detail. This file changes only the config, in the other direction:

* 320 px, about half of the native image tokens;
* rank 32, batch 8 with no accumulation, with gradient checkpointing;
* lr 4e-4, so the short clock moves the adapter further.

Together these give about twice as many galaxies and twice as many optimiser steps. The program and its training
rule are a949be4cdc6a's.
"""

import dspy

from search import program_api as api

IDEA = ("a949be4cdc6a's all-ten-lines greedy call, config tilted toward more galaxies and steps: 320 px, rank 32, "
        "batch 8 x 1 with checkpointing, lr 4e-4, vision LoRA.")

CONFIG = {"image_size": 320, "lora_rank": 32, "train_vision": True, "lr": 0.0004, "batch_size": 8,
          "grad_checkpoint": True, "warmup_steps": 30}


def instructions():
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            "Galaxy Zoo volunteers answered ten questions about its shape; a later question was answered by the "
            "volunteers whom an earlier answer led to it. Write all ten lines below, every one of them, in this "
            "order: for each answer the whole percentage (0 to 100) of the volunteers asked that question who "
            "chose it, the numbers of a line adding up to 100. If no volunteer would have been led to a question, "
            "still write its line, with equal shares.\n" + lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.votes = dspy.Predict(api.GalaxyVotes.with_instructions(instructions()))

    def forward(self, image):
        vals = api.parse(str(api.ask(self.votes, image) or ""))
        return api.result(api.clip(api.normalise(vals)))


def share_numbers(question, fractions):
    values = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [int(round(100.0 / k))] * k
    return [int(round(100.0 * min(1.0, max(0.0, float(v))))) for v in values]


def question_line(question, fractions):
    nums = share_numbers(question, fractions)
    return question + ": " + " ".join(a + "=" + str(n) for a, n in zip(api.QUESTIONS[question], nums))


def target_reply(request_text, fractions):
    """All ten lines "<question>: <answer>=N ..." for every question of api.QUESTIONS, in that order, with N the
    whole percentage of volunteers (the fraction clipped to [0, 1] and rounded). For a question nobody was asked
    for this galaxy (its fractions None), the line is still written, with equal shares: N = round(100 / k) for
    each of its k answers. The request text is not used: every request of this program is the same ten-line
    request."""
    return "\n".join(question_line(q, fractions) for q in api.QUESTIONS)
