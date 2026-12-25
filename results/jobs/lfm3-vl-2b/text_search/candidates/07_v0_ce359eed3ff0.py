"""One request per galaxy whose reply is ten short lines, "a: 70 25 5" through "j: ...". Each line has a fixed tag
for one question, in api.QUESTIONS order, and the whole percentages of its answers in api.QUESTIONS order. The
answer names are not written, so a reply is roughly 90 tokens instead of 200 or more. That is what lets 4
sampled replies fit in the scoring clock; 2f979c9d2433 was too slow with 6 long replies.

All ten lines are always written, and a question nobody was led to gets equal shares (never scored), so no place
goes unread. The replies are sampled at temperature 1, read by a small tag parser (percentages to fractions; a
line with the wrong count of numbers stays without a value), averaged place by place (api.mean), divided per
question by their sum and clipped. The point is the model's mean instead of the greedy mode of its digits.
Trained at 288 px with vision LoRA.
"""

import re
import string

import dspy

from search import program_api as api

IDEA = ("One request, compact tagged ten-line numbers (all lines, equal shares where unasked), read as the plain "
        "mean of 4 replies sampled at T=1 (model mean, not greedy mode); 288 px, vision LoRA.")

CONFIG = {"image_size": 288, "lora_rank": 32, "train_vision": True, "lr": 0.0002, "batch_size": 8,
          "grad_accum": 1, "grad_checkpoint": True}

SAMPLES = 4
TEMPERATURE = 1.0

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
        replies = api.ask_samples(self.votes, image, SAMPLES, temperature=TEMPERATURE)
        parsed = [read(r) for r in (replies or [])]
        if not parsed:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.mean(parsed))))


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
