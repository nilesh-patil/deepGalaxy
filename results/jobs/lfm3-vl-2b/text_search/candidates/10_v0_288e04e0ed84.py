"""One greedy request per galaxy. The reply is ten short lines, "a: 70 25 5" through "j: ...". Each line has a fixed
tag for one question, in api.QUESTIONS order, and the whole percentages of its answers in api.QUESTIONS order. The
answer names are not written, so the reply is about 90 tokens instead of about 200, and almost every target token
is a number.

All ten lines are always written; a question nobody was led to gets equal shares, which are never scored. That
was a949be4cdc6a's key change, which removed every unread value. The config is exactly a949be4cdc6a's (native
424 px, rank 64, vision LoRA, lr 2e-4, 4 x 2, checkpointing), so only the reply format differs from the best file
so far.

ce359eed3ff0 used this format with 4 sampled replies and timed out. Here there is one greedy reply, so scoring
takes less time than a949be4cdc6a's. A small tag parser reads the reply: percentages become fractions, and a line
with the wrong count of numbers stays without a value. The values are divided per question by their sum and
clipped.
"""

import re
import string

import dspy

from search import program_api as api

IDEA = ("Compact tagged numbers-only ten lines ('a: 70 25 5', all lines, equal shares where unasked), one greedy "
        "call; exactly a949be4cdc6a's native-px rank-64 config, so only the reply format changes.")

CONFIG = {"lora_rank": 64, "train_vision": True, "lr": 0.0002, "batch_size": 4, "grad_accum": 2,
          "grad_checkpoint": True, "warmup_steps": 30}

ORDER = list(api.QUESTIONS)
TAGS = string.ascii_lowercase[:len(ORDER)]
QUESTION_OF_TAG = {t: q for t, q in zip(TAGS, ORDER)}
LINE = re.compile(r"^\s*([a-z])\s*[:.)]\s*(.*)$")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def key_lines():
    return "\n".join(f"{t}: " + " ".join(api.QUESTIONS[q]) + f"   (question '{q}')" for t, q in zip(TAGS, ORDER))


def instructions():
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            "Galaxy Zoo volunteers answered ten questions about its shape; a later question was answered by the "
            "volunteers whom an earlier answer led to it. Write ten lines, one per question, each starting with "
            "its letter and a colon, followed by the whole percentages (0 to 100) of that question's volunteers who "
            "chose each answer, in the order given below, separated by spaces and adding up to 100. If no "
            "volunteer would have been led to a question, still write its line with equal shares. The questions "
            "and the order of their answers:\n" + key_lines())


def read(text):
    found = {}
    for line in str(text or "").splitlines():
        m = LINE.match(line)
        if not m:
            continue
        q = QUESTION_OF_TAG.get(m.group(1))
        if q is None or q in found:
            continue
        nums = NUMBER.findall(m.group(2))
        if len(nums) != len(api.QUESTIONS[q]):
            continue
        found[q] = [float(n) / 100.0 for n in nums]
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.votes = dspy.Predict(api.GalaxyVotes.with_instructions(instructions()))

    def forward(self, image):
        vals = read(api.ask(self.votes, image))
        return api.result(api.clip(api.normalise(vals)))


def share_numbers(question, fractions):
    values = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [int(round(100.0 / k))] * k
    return [int(round(100.0 * min(1.0, max(0.0, float(v))))) for v in values]


def target_reply(request_text, fractions):
    """Ten lines, one per question of api.QUESTIONS in that order, tagged a, b, c, ...: "<tag>: N N ...", with N
    the whole percentage of volunteers for each answer in api.QUESTIONS order (the fraction clipped to [0, 1] and
    rounded). For a question nobody was asked for this galaxy (its fractions None), the line is still written,
    with equal shares: N = round(100 / k) for each of its k answers. The request text is not used: every request
    of this program is the same one request."""
    return "\n".join(f"{t}: " + " ".join(str(n) for n in share_numbers(q, fractions)) for t, q in zip(TAGS, ORDER))
