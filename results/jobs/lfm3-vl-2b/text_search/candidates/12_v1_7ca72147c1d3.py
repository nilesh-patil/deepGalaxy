"""Two greedy requests per galaxy, each asking for all ten lines "<question>: <answer>=N ...". One lists and writes
the questions in api.QUESTIONS order, the other in reverse order. So the second reply writes each line with
different preceding lines, and its errors are partly independent of the first's. The two replies are read line
by line (each line by its question name, with api.parse_question), averaged place by place (api.mean), divided
per question by their sum and clipped.

Greedy decoding gives one mode of the digits. Sampled means timed out twice (2f979c9d2433, ce359eed3ff0), because
sampled replies are long and uncertain. Two greedy calls are a cheap, time-safe average. All ten lines are
always written, with equal shares where nobody was asked, as in a949be4cdc6a, so nothing is left unread.

The config is candidate 1's (320 px, rank 32, batch 8, lr 4e-4), so this file and candidate 1 differ only in the
two-order mean. Scoring is 600 calls of about 200 tokens each at 320 px, roughly twice a949be4cdc6a's 250 s.
"""

import re

import dspy

from search import program_api as api

IDEA = ("Mean of two greedy all-ten-line calls, questions in forward and reverse order (partly independent "
        "errors), read per line by name; 320 px, rank 32, batch 8, lr 4e-4, vision LoRA.")

CONFIG = {"image_size": 320, "lora_rank": 32, "train_vision": True, "lr": 0.0004, "batch_size": 8,
          "grad_checkpoint": True, "warmup_steps": 30}

FORWARD = list(api.QUESTIONS)
REVERSE = list(reversed(FORWARD))
NAME = re.compile(r"^\s*([A-Za-z0-9-]+)\s*:")


def instructions(order):
    lines = "\n".join(api.FORMAT_LINES[q] for q in order)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            "Galaxy Zoo volunteers answered ten questions about its shape; a later question was answered by the "
            "volunteers whom an earlier answer led to it. Write all ten lines below, every one of them, in exactly "
            "the order they are listed: for each answer the whole percentage (0 to 100) of the volunteers asked "
            "that question who chose it, the numbers of a line adding up to 100. If no volunteer would have been "
            "led to a question, still write its line, with equal shares.\n" + lines)


def read(text):
    found = {}
    for line in str(text or "").splitlines():
        m = NAME.match(line)
        if not m:
            continue
        q = m.group(1)
        if q not in api.QUESTIONS or q in found:
            continue
        found[q] = api.parse_question(line, q)
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.votes_forward = dspy.Predict(api.GalaxyVotes.with_instructions(instructions(FORWARD)))
        self.votes_reverse = dspy.Predict(api.GalaxyVotes.with_instructions(instructions(REVERSE)))

    def forward(self, image):
        replies = [api.ask(self.votes_forward, image), api.ask(self.votes_reverse, image)]
        parsed = [read(r) for r in replies]
        return api.result(api.clip(api.normalise(api.mean(parsed))))


def order_in(request_text):
    """The questions in the order their format lines appear in the request; api.QUESTIONS order if any is missing."""
    lines = [line.rstrip() for line in str(request_text or "").splitlines()]
    pos = {}
    for q in api.QUESTIONS:
        want = api.FORMAT_LINES[q]
        idx = None
        for i, line in enumerate(lines):
            if line == want:
                idx = i
                break
        if idx is None:
            return list(api.QUESTIONS)
        pos[q] = idx
    return sorted(api.QUESTIONS, key=lambda q: pos[q])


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
    """All ten lines "<question>: <answer>=N ...", one per question of api.QUESTIONS, with N the whole percentage
    of volunteers (the fraction clipped to [0, 1] and rounded). The lines are in the order in which the request
    lists the questions' format lines (api.FORMAT_LINES): forward for one predictor, reverse for the other. If
    any format line is missing from the request, they are in api.QUESTIONS order. For a question nobody was asked
    for this galaxy (its fractions None), the line is still written, with equal shares: N = round(100 / k) for
    each of its k answers."""
    return "\n".join(question_line(q, fractions) for q in order_in(request_text))
