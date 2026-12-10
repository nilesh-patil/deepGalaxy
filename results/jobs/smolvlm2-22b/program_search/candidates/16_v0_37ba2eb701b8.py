"""One request per galaxy. The model imagines that ten volunteers were asked each question and writes, on one
numbered line per question, how many of the ten chose each answer: single digits in a fixed order, adding up to
10. Each line is read by a dedicated parser, falling back to the standard parser for any line in the named form.
Each question's values are divided by their sum, which turns the counts into fractions, and are clipped. There is
no optimisation step.

Why: asked for percentages, the model writes round, extreme numbers (0, 50, 100), the same for every galaxy.
Asking how a small crowd splits asks for a split directly, and a count of ten makes 1, 2 or 3 dissenters an easy
thing to write. The reply is the shortest of any full-coverage format so far (one digit per answer), which keeps
it fast to score."""

import re

import dspy

from search import program_api as api

IDEA = ("One short call: per question, how many of ten imagined volunteers chose each answer (single digits); "
        "counts divided by their sum per question; no optimisation.")

ORDER = tuple(api.QUESTIONS)
LINE = re.compile(r"^\s*[*#]*\s*(?:[Qq](?:uestion)?\s*)?(\d+)\s*[:.)\-]\s*(.*)$")
NUMBER = re.compile(r"\d+(?:\.\d+)?")

BASE = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as Galaxy Zoo volunteers saw it: small "
        "and a little blurry, centred in the frame. Imagine that ten Galaxy Zoo volunteers looked at it and were "
        "asked each of the questions below, as a tree: the first question is about everything, and each later "
        "question is about galaxies whose earlier answers lead to it. For every question, say how many of the ten "
        "volunteers would choose each answer. Give a split for every question, even one that only a few volunteers "
        "would reach. Volunteers often disagree when a feature is faint, small or ambiguous, so a few of the ten "
        "usually choose a different answer from the rest.")


def rows():
    return "\n".join(str(i) + ". " + q + " - answers in this order: " + ", ".join(api.QUESTIONS[q])
                     for i, q in enumerate(ORDER, 1))


def tail():
    first = " ".join("N" for a in api.QUESTIONS[ORDER[0]])
    return ("Reply with exactly " + str(len(ORDER)) + " lines and nothing else. Line n starts with the question "
            "number n and a colon, then how many of the ten volunteers chose each of that question's answers in the "
            "order listed, whole numbers from 0 to 10 separated by single spaces, adding up to 10. The first line has "
            "the form: 1: " + first)


INSTRUCTION = BASE + "\n\nThe questions:\n" + rows() + "\n\n" + tail()


def read_counts(text):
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
        k = len(api.QUESTIONS[q])
        if "=" in rest:
            vals = api.parse_question(rest, q)
            if all(v is not None for v in vals):
                found[q] = vals
            continue
        nums = NUMBER.findall(rest)
        if len(nums) == k:
            found[q] = [float(n) for n in nums]
    return found


def read(text):
    found = read_counts(text)
    vals = list(api.values(found))
    if len(found) < len(ORDER):
        ten = list(api.parse(text))
        for q in ORDER:
            if q not in found:
                s = api.question_slice(q)
                vals[s] = ten[s]
    return api.clip(api.normalise(vals))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTION))

    def forward(self, image):
        return api.result(read(api.ask(self.predict, image)))
