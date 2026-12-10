"""One request per galaxy: the image, then an instruction asking for ten compact lines,
"<question>: N N ...", with the numbers in the fixed order of that question's answers (the instruction lists the
order). A dedicated parser reads each line whose question name is known and which holds exactly one number per
answer, and turns the percentages into fractions. Each question's values are divided by their sum and clipped. A line
that cannot be read leaves its question without a value.

Why: leaving out the answer names cuts the reply to about a third of the standard format's length, so training is
cheaper per galaxy and decoding is faster. Images are trained and served at 256 px, which keeps the galaxy's
structure while shortening the image part of the sequence. The vision tower gets LoRA too, so the visual features can
adapt to bars, bulges and spiral arms in 20 minutes of training.

No optimisation step. No examples. The program carries no numbers of its own."""

import re

import dspy

from search import program_api as api

IDEA = "Single call with a compact ten-line reply (bare numbers in fixed answer order) and its own parser; 256-px images, vision LoRA, rank 32."

CONFIG = {'image_size': 256, 'train_vision': True, 'lora_rank': 32, 'lr': 0.0003, 'augment': 'flip_rot90'}


def hint(question):
    return (question + ": " + " ".join("N" for a in api.QUESTIONS[question])
            + "   (" + ", ".join(api.QUESTIONS[question]) + ")")


INSTRUCTIONS = (
    "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered ten questions "
    "about its shape. For each question, estimate what percentage of the volunteers who were asked it chose each "
    "answer. Reply with exactly ten lines, one per question, in this order and format. Each N is a whole number "
    "from 0 to 100, and the numbers of a line add up to 100. Write them in the order of the answers given in "
    "brackets, and do not write the brackets:\n" + "\n".join(hint(q) for q in api.QUESTIONS))

LINE = re.compile(r"^\s*([^:]+?)\s*:\s*(.*)$")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def read_reply(text):
    """Ten compact lines -> 30 values (percentages turned into fractions); None for a question whose line is
    missing or does not hold exactly one number per answer."""
    found = {}
    for raw in str(text).splitlines():
        m = LINE.match(raw.strip())
        if not m:
            continue
        q = m.group(1).strip().lower()
        if q not in api.QUESTIONS or q in found:
            continue
        nums = NUMBER.findall(m.group(2))
        if len(nums) == len(api.QUESTIONS[q]):
            found[q] = [float(n) / 100.0 for n in nums]
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        return api.result(api.clip(api.normalise(read_reply(api.ask(self.predict, image)))))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    vals = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in vals):
        return [1.0 / k] * k
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    return [v / total for v in vals] if total > 0 else [1.0 / k] * k


def compact_line(question, fractions):
    return question + ": " + " ".join(str(int(round(100 * v))) for v in shares(question, fractions))


def target_reply(request_text, fractions):
    """Every request of this program is the same compact ten-line request. So the target is always ten lines
    "<question>: N N ..." in the order of api.QUESTIONS. The numbers are the volunteers' percentages for that
    question's answers in the order of api.QUESTIONS[question], each rounded to a whole number. A question nobody
    was asked for this galaxy (its fractions are None) gets equal shares: 100 split evenly and rounded, e.g.
    "33 33 33"."""
    return "\n".join(compact_line(q, fractions) for q in api.QUESTIONS)
