"""One greedy call per galaxy, made cheap to train on and to answer.

The training clock is the scarce resource: each training pair costs one forward and backward pass over the
image tokens, the instruction tokens and the reply tokens. This file cuts all three.
* The image is 224 px, about a quarter of the image tokens of 424 px.
* The instruction is short and has no reasoning.
* The reply is compact. It has ten lines "<question>: N N ...", the answers' whole percentages in the order of
  api.QUESTIONS, and no answer names.
So the adapter sees several times more galaxies in 1200 s than with the stored prompt's long request and
reply.

Replies are read by a small parser of that format. A line that is not in the compact form is read with
api.parse_question. Each question is then divided by its sum and clipped. A question whose line is missing
stays without a value.
"""

import re

import dspy

from search import program_api as api

IDEA = "Single greedy call, compact ten-line numeric reply, short instruction, 224px images: maximise training pairs per second."

CONFIG = {
    "image_size": 224,
    "lora_layers": "all",
    "lr": 3e-4,
    "augment": "flip_rot90",
}


def answer_order_lines():
    return "\n".join(q + ": " + " ".join(api.QUESTIONS[q]) for q in api.QUESTIONS)


INSTRUCTIONS = (
    "This is an SDSS galaxy image. Galaxy Zoo volunteers answered ten questions about it. For each question, "
    "estimate the percentage of volunteers who chose each answer. Reply with exactly ten lines, one per question "
    "in the order below. Each line is the question name, a colon, then the percentages of its answers in the "
    "order listed, as whole numbers separated by spaces and adding up to 100. Write nothing else.\n"
    + answer_order_lines()
)

LINE = re.compile(r"^[\s*#>-]*([A-Za-z][A-Za-z-]*[A-Za-z])\s*\**\s*:\s*(.*)$")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def read_reply(text):
    """The 30 values from a compact reply. Percentages become fractions; a question without a readable line
    stays without a value."""
    found = {}
    for line in (text or "").splitlines():
        m = LINE.match(line)
        if not m:
            continue
        q = m.group(1).strip().lower()
        if q not in api.QUESTIONS or q in found:
            continue
        rest = m.group(2)
        k = len(api.QUESTIONS[q])
        if "=" in rest:
            vals = api.parse_question(rest, q)
            if any(v is not None for v in vals):
                found[q] = list(vals)
            continue
        nums = NUMBER.findall(rest)
        if len(nums) == k:
            found[q] = [float(x) / 100.0 for x in nums]
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        try:
            text = api.ask(self.predict, image)
        except Exception:
            text = ""
        return api.result(api.clip(api.normalise(read_reply(text or ""))))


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
    """The program has one kind of request, so the target is always the same ten lines in the order of
    api.QUESTIONS. Each line is "<question>: N N ...", where N is each answer's share of the question's
    volunteers as a whole percentage (rounded), in the order of api.QUESTIONS[question]. For a question nobody
    was asked for this galaxy (its fractions are None) the line gives every answer an equal share: 100/k
    rounded, k being the number of its answers. request_text is not used."""
    return "\n".join(q + ": " + " ".join(str(int(round(100 * s))) for s in shares_of(q, fractions))
                     for q in api.QUESTIONS)
