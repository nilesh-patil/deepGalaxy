"""One greedy call per galaxy. The reply is ten short lines, one per question in the order of api.QUESTIONS, each
'qN' followed by that question's percentages as bare whole numbers in the order of its answers ("q1 62 35 3").
This is about half the tokens of the ten-line named format, so training sees more galaxies in its clock and
scoring is fast. A small parser reads each line (percentages -> fractions; a line with too few numbers is left
without values). Each question is divided by its sum and clipped. The adapter is also trained on the vision tower
with rank 32."""

import re

import dspy

from search import program_api as api

IDEA = "Single compact call: ten 'qN a b c' lines of bare percentages (half the tokens), LoRA rank 32 incl. vision tower."

MAX_REPLY = 120
ORDER = tuple(api.QUESTIONS)

DESCRIBE = {
    "smooth-or-featured": "is the galaxy simply smooth and rounded with no sign of a disk, does it have features "
                          "or a disk, or is the image a star or artifact?",
    "disk-edge-on": "could this be a disk viewed edge-on?",
    "has-spiral-arms": "is there any sign of a spiral arm pattern?",
    "bar": "is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "how prominent is the central bulge, compared with the rest of the galaxy?",
    "how-rounded": "how rounded is it?",
    "bulge-shape": "does the galaxy have a bulge at its centre? If so, what shape?",
    "spiral-winding": "how tightly wound do the spiral arms appear?",
    "spiral-arm-count": "how many spiral arms are there?",
    "something-odd": "is there anything odd about the galaxy?",
}


def instruction_text():
    rows = []
    for i, q in enumerate(ORDER):
        rows.append(f"q{i + 1} {q} ({DESCRIBE.get(q, q)}) answers in this order: " + ", ".join(api.QUESTIONS[q]))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown on Galaxy Zoo. For every "
            "question, give the percentage of the volunteers asked it who chose each answer for this galaxy.\n"
            + "\n".join(rows)
            + "\nReply with exactly ten lines and nothing else, one per question, 'q' and its number followed by "
              "the percentages as whole numbers in the answer order above, adding up to 100 on each line, "
              "for example: q1 62 35 3")


LINE = re.compile(r"q\s*(\d+)\s*[:.)=-]?\s*([^\n]*)", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def read_reply(text):
    found = {}
    for m in LINE.finditer(text or ""):
        i = int(m.group(1)) - 1
        if i < 0 or i >= len(ORDER) or ORDER[i] in found:
            continue
        q = ORDER[i]
        k = len(api.QUESTIONS[q])
        nums = NUMBER.findall(m.group(2))
        if len(nums) >= k:
            found[q] = [float(x) / 100.0 for x in nums[:k]]
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(instruction_text()), max_tokens=MAX_REPLY)

    def forward(self, image):
        try:
            reply = api.ask(self.predict, image)
        except Exception:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(read_reply(reply or ""))))


CONFIG = {'lora_rank': 32, 'train_vision': True, 'lr': 0.0003, 'batch_size': 4, 'grad_accum': 2}


def shares(question, fractions):
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """The only request is the ten-line one, so the target is always ten lines 'q<i> N N ...' (i = 1..10 in the
    order of api.QUESTIONS), N the volunteers' percentage for each answer in api.QUESTIONS order, rounded to a whole
    number. A question nobody was asked for this galaxy (its fractions are None) gets equal shares: 100 split
    evenly over its answers, each rounded."""
    lines = []
    for i, q in enumerate(ORDER):
        lines.append(f"q{i + 1} " + " ".join(str(int(round(100 * v))) for v in shares(q, fractions)))
    return "\n".join(lines)
