"""The stage-d single call (the image, the stored optimised prompt, the ten-line reply, the standard parser).
Before the ten lines, the model writes one short line starting with 'Seen:'. It names, in a fixed order and a few
words, what it sees: smooth or featured, how round, edge-on or not, spiral arms, bar, bulge. The standard parser
reads the ten lines; the 'Seen:' line matches none of them. Each question is divided by its sum and the values
are clipped. There is no optimisation step.

Why: asked for numbers alone, the model wrote the same numbers for every galaxy. A small model's short caption
does vary from image to image. Written first, it sits in front of the numbers like a reasoning step, so the
numbers can follow what was seen. The line is kept to a few words so that scoring stays within the time limit."""

import dspy

from search import program_api as api

IDEA = ("Stored ten-line call, but the model first writes one short 'Seen:' line naming the visible features in a "
        "fixed order, then the ten lines (standard parser); no optimisation.")


def format_block():
    return "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)


SEEN = ("\n\nBefore those ten lines, write one first line that starts with 'Seen:' followed by at most twelve words "
        "naming what you see in the image, in this order: smooth or featured, how round or elongated, edge-on or "
        "not, spiral arms or not, bar or not, bulge size. Base the percentages on what you saw. After the 'Seen:' "
        "line, write exactly these ten lines and nothing else, each N a whole number from 0 to 100, the numbers on "
        "each line adding up to 100:\n")


def instruction():
    base = api.stored_prompt() or api.SEED_INSTRUCTIONS
    return str(base).rstrip() + SEEN + format_block()


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(instruction()))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.clip(api.parse(api.ask(self.predict, image))))))
