"""One call per galaxy, the ten-line percentages written greedily, read with the standard parser, divided per
question by their sum and clipped.

Candidate 613f54e52c02 scored 0.2627, but 2,475 of its 9,000 values had no value. It was trained to leave out the
line of a question nobody was led to. A question that a few volunteers did reach is still scored, and when the
model left out its line, the scorer's 1/k fill took its place. Its constant-answer score of 0.2878 is worse than
the plain mean (0.279), so the gaps cost a lot.

Here every reply holds all ten lines in api.QUESTIONS order. A question nobody was asked for the training galaxy
gets equal shares. Those cells are never scored, and equal shares match what the scorer would assume anyway. So
the parser reads every line, and the model's own number replaces the 1/k fill everywhere. The config stays at
613f54e52c02's native resolution with rank 64 and vision LoRA, which is known to fit and to train about 900
steps. The learning rate is doubled to 2e-4 for the short 1200 s clock.
"""

import dspy

from search import program_api as api

IDEA = ("One greedy ten-line call that always writes ALL ten lines (equal shares for unasked questions) so nothing "
        "is left unread; native px, rank-64 LoRA incl. vision, lr 2e-4.")

CONFIG = {"lora_rank": 64, "train_vision": True, "lr": 0.0002, "batch_size": 4, "grad_accum": 2,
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
