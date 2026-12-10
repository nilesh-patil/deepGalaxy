# Note on the failed short trial: the reported error ("failed to run command '~/.pixi/bin/pixi':
# No such file or directory") comes from the harness's environment: the pixi executable it launches is missing.
# It is not raised by anything in this file. The file passes the source rules as written (imports only re, dspy and
# the api; no numeric literal collections; no private names; no fitted numbers), so it is unchanged below. The
# trial should be re-run once pixi is installed or its path is fixed.
"""One request per galaxy. The model first writes one short sentence about what it sees in the image: overall
shape, any disk, spiral arms, bar, bulge, roundness or anything odd. It then writes the word ESTIMATES and one
numbered line per question with that question's percentages in a fixed order. Only the part after the last
ESTIMATES is read, by a dedicated parser that falls back to the standard parser for any line in the named form.
Percentages become fractions, each question is divided by its sum, and values are clipped. There is no
optimisation step.

Why: asked for numbers directly, the model wrote the same numbers for every galaxy, and letter or Yes/No
probabilities did not move with the image either. A small model's short caption of an image does vary from galaxy
to galaxy. Writing it first puts that description in front of the numbers, where it can steer them, as in a
reasoning step. The short line format keeps the reply cheap enough to score."""

import re

import dspy

from search import program_api as api

IDEA = ("One call: a one-sentence description of the galaxy, then 'ESTIMATES' and numbered percentage lines per "
        "question; only the part after ESTIMATES is parsed; no optimisation.")

ORDER = tuple(api.QUESTIONS)
LINE = re.compile(r"^\s*[*#]*\s*(?:[Qq](?:uestion)?\s*)?(\d+)\s*[:.)\-]\s*(.*)$")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
MARK = re.compile(r"estimates", re.IGNORECASE)

BASE = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as Galaxy Zoo volunteers saw it: small "
        "and a little blurry, centred in the frame. Volunteers answered a tree of questions about it. The first "
        "question was asked of everyone, and each later question only of the volunteers whose earlier answers led "
        "to it. For every question below, estimate what percentage of the volunteers who were asked it chose each "
        "answer. Give a split for every question, even one that only a few volunteers would reach. Volunteers often "
        "disagree when a feature is faint, small or ambiguous, so the percentages are rarely exactly 0, 50 or 100.")


def rows():
    return "\n".join(str(i) + ". " + q + " - answers in this order: " + ", ".join(api.QUESTIONS[q])
                     for i, q in enumerate(ORDER, 1))


def tail():
    first = " ".join("N" for a in api.QUESTIONS[ORDER[0]])
    return ("First write one sentence of at most 25 words describing what you see: the overall shape, whether a "
            "disk, spiral arms, a bar or a bulge can be seen, how round it is, and anything odd. Base your "
            "percentages on that description.\nThen write a line with the single word ESTIMATES, followed by exactly "
            + str(len(ORDER)) + " lines and nothing else. Line n starts with the question number n and a colon, "
            "then the percentages of that question's answers in the order listed, whole numbers separated by single "
            "spaces, adding up to 100. The first of these lines has the form: 1: " + first)


INSTRUCTION = BASE + "\n\nThe questions:\n" + rows() + "\n\n" + tail()


def estimates(text):
    text = str(text or "")
    marks = list(MARK.finditer(text))
    return text[marks[-1].end():] if marks else text


def read_compact(text):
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
            found[q] = [float(n) / 100.0 for n in nums]
    return found


def read(text):
    part = estimates(text)
    found = read_compact(part)
    vals = list(api.values(found))
    if len(found) < len(ORDER):
        ten = list(api.parse(part))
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
