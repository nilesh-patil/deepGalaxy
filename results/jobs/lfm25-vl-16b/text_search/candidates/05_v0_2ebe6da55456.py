"""One request per galaxy: the image, then an instruction asking for ten compact lines, one per question in the
order of api.QUESTIONS. Each line holds only that question's percentages, in the order of its answers, separated by
spaces. No question names and no answer names. A dedicated parser reads the lines in two ways. A line that starts
with a known question name followed by a colon is read as that question. Otherwise the i-th non-empty line is read as
the i-th question. A line is read only if it holds exactly one number per answer. The percentages are turned into
fractions, each question's values are divided by their sum, and the values are clipped. A line that cannot be read
leaves its question without a value.

Why: earlier candidates show that decoding time decides whether scoring finishes. Seven one-line calls per galaxy
took 1068 s. Five ten-line replies per galaxy did not finish. The standard ten-line reply spends most of its tokens
on names. With bare numbers the reply is about 40 to 70 tokens, so one greedy call per galaxy fits easily, and every
trained token is a number. The instruction is the short general one, not the stored prompt. The given candidate used
the stored prompt with the same batch and ran out of memory, probably because that prompt is long. Images stay at
full size. The language side gets LoRA rank 32, lr 3e-4, batch 8, the setting that trained without trouble in an
earlier round.

No optimisation step. No examples. The program carries no numbers of its own."""

import re

import dspy

from search import program_api as api

IDEA = "Single call, compact reply (ten lines of bare percentages, fixed order, own parser), full-size images, language LoRA rank 32: fast enough to score, every trained token a number."

CONFIG = {'lora_rank': 32, 'lr': 0.0003, 'batch_size': 8, 'warmup_steps': 30, 'augment': 'flip_rot90'}

INSTRUCTIONS = (
    "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered ten questions "
    "about its shape. For each question, estimate what percentage of the volunteers who were asked it chose each "
    "answer. Reply with exactly ten lines and nothing else, one line per question, in the order listed below. A line "
    "holds only the percentages of that question's answers, in the order its answers are listed, as whole numbers "
    "from 0 to 100 separated by single spaces and adding up to 100. Do not write question names or answer names. "
    "The questions, each with its answers in order:\n"
    + "\n".join(q + ": " + ", ".join(api.QUESTIONS[q]) for q in api.QUESTIONS))

NUMBER = re.compile(r"\d+(?:\.\d+)?")


def read_compact(text):
    """Ten compact lines -> 30 values (percentages turned into fractions). A line may start with a known question
    name and a colon; otherwise the i-th non-empty line is the i-th question. A question whose line is missing or
    does not hold exactly one number per answer stays without a value."""
    order = list(api.QUESTIONS)
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    found = {}
    for i, raw in enumerate(lines):
        body, q = raw, None
        if ":" in raw:
            head, body = raw.rsplit(":", 1)
            words = head.strip().lower().split()
            if words and words[-1] in api.QUESTIONS:
                q = words[-1]
        if q is None and i < len(order):
            q = order[i]
        if q is None or q in found:
            continue
        nums = NUMBER.findall(body)
        if len(nums) == len(api.QUESTIONS[q]):
            found[q] = [float(n) / 100.0 for n in nums]
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        return api.result(api.clip(api.normalise(read_compact(api.ask(self.predict, image)))))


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
    return " ".join(str(int(round(100 * v))) for v in shares(question, fractions))


def target_reply(request_text, fractions):
    """Every request of this program is the same compact ten-line request, so the target is always ten lines in
    the order of api.QUESTIONS. Each line is that question's percentages in the order of api.QUESTIONS[question],
    each rounded to a whole number and separated by single spaces, with no names (e.g. "80 15 5"). A question
    nobody was asked for this galaxy (its fractions are None) gets equal shares: 100 split evenly and rounded,
    e.g. "33 33 33", "50 50", "25 25 25 25" or "17 17 17 17 17 17"."""
    return "\n".join(compact_line(q, fractions) for q in api.QUESTIONS)
