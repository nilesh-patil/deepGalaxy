"""One greedy call per question, walking the question tree. Each request names one question with a plain-language
description and asks for the one-line api.FORMAT_LINES reply ("disk-edge-on: yes=N no=N"), read with
api.parse_question (percentages -> fractions), divided by the sum and clipped. The walk follows every answer whose
value is above zero or unread, so in training it follows the volunteers' own tree. Each reply is about 15 tokens;
the adapter (rank 32) is trained with arbitrary rotations and flips, since a galaxy's votes do not depend on its
orientation."""

import re

import dspy

from search import program_api as api

IDEA = "Tree walk, one short written-percentage line per question; rank-32 adapter with arbitrary-rotation augmentation."

MAX_REPLY = 48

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

QUESTION_MARK = re.compile(r"Question ([a-z][a-z0-9-]*):")


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown on Galaxy Zoo. Volunteers "
            "were asked the question below about it.\n"
            f"Question {question}: {DESCRIBE.get(question, question)} (answers: {answers})\n"
            "Estimate what percentage of the volunteers asked it chose each answer. Reply with exactly one line in "
            "this format, each N a whole number from 0 to 100, the numbers adding up to 100:\n"
            + api.FORMAT_LINES[question])


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q)), max_tokens=MAX_REPLY)
                    for q in api.QUESTIONS}

    def read(self, question, image):
        try:
            reply = api.ask(self.ask[question], image)
        except Exception:
            return [api.NO_VALUE] * len(api.QUESTIONS[question])
        return api.parse_question(reply or "", question)

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = self.read(q, image)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


CONFIG = {'lora_rank': 32, 'lr': 0.0002, 'batch_size': 8, 'augment': 'flip_rot', 'warmup_steps': 30}


def shares(question, fractions):
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """Every request asks about one question (named in the line 'Question <name>:'), so the target is that
    question's one line '<question>: <answer>=N ...' in api.QUESTIONS order, N the volunteers' percentage rounded
    to a whole number. A question nobody was asked for this galaxy (its fractions are None) gets equal shares: 100
    split evenly over its answers, each rounded."""
    m = QUESTION_MARK.search(request_text or "")
    question = m.group(1) if m and m.group(1) in api.QUESTIONS else api.FIRST_QUESTION
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], shares(question, fractions)))
