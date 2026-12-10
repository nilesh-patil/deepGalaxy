"""One request per galaxy with a compact reply format: ten numbered lines, each only the percentages of that
question's answers in a fixed order ("3: N N"). This is about a third of the tokens of the named ten-line
format. The time saved pays for two sampled replies (temperature 0.7, seeds set by the harness) in place of one
greedy reply. Each reply is read by a parser for that format. The percentages become fractions. A line whose
count of numbers is wrong is left without a value, unless it can be read in the named form. Each question is
divided by its sum and clipped, and the two replies are averaged place by place. There is no optimisation step.

Why: five sampled replies in the long format were too slow to score, and one greedy reply collapses to a
constant. Short replies make averaging affordable."""

import re

import dspy

from search import program_api as api

IDEA = ("Compact numbered reply (ten lines of bare percentages), plain mean of two sampled replies read by a "
        "dedicated parser; no optimisation step.")

ORDER = tuple(api.QUESTIONS)
SAMPLES = 2
TEMPERATURE = 0.7

LINE = re.compile(r"^\s*[Qq]?(\d+)\s*[:.)\-]\s*(.*)$")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def instructions():
    rows = []
    for i, q in enumerate(ORDER, 1):
        rows.append(str(i) + ": " + q + " (answers in this order: " + ", ".join(api.QUESTIONS[q]) + ")")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered ten "
            "questions about its shape. For each question, estimate what percentage of volunteers chose each "
            "answer. Look at the image closely: volunteers split their votes when a feature is faint, small or "
            "ambiguous, so use uneven numbers, not only 0, 50 and 100.\n\nThe questions:\n" + "\n".join(rows)
            + "\n\nReply with exactly ten lines and nothing else. Each line is the question number, a colon, then "
            "the percentages of its answers in the order given, separated by single spaces, whole numbers adding "
            "up to 100. The form of a line for question 1 is: 1: N N N")


def read(text):
    found = {}
    for line in str(text or "").splitlines():
        m = LINE.match(line)
        if not m:
            continue
        i = int(m.group(1))
        if not 1 <= i <= len(ORDER):
            continue
        q = ORDER[i - 1]
        if q in found:
            continue
        rest = m.group(2)
        nums = NUMBER.findall(rest)
        if len(nums) == len(api.QUESTIONS[q]):
            found[q] = [float(n) / 100.0 for n in nums]
        else:
            vals = api.parse_question(rest, q)
            if any(v is not None for v in vals):
                found[q] = vals
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(instructions()))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, n=SAMPLES, temperature=TEMPERATURE)
        read_all = [api.clip(api.normalise(api.clip(read(r)))) for r in replies]
        if not read_all:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.mean(read_all)))
