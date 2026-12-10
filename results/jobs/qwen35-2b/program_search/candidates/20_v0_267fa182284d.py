"""One call per galaxy, asked differently. The model imagines twenty Galaxy Zoo volunteers looking at the image.
It first writes one sentence on what it sees. Then, for each question, it writes how many of the twenty chose
each answer, in the usual ten-line format, with each line adding up to 20. A follow-up question is counted as if
all twenty had been asked it, which is what is scored.

Counting people, rather than writing percentages, should make a small model split the votes instead of putting
100 on one answer. The standard parser reads the lines, and each question's values are divided by their sum,
which turns the counts into fractions. A line that cannot be read stays without a value. Values are clipped.
No optimisation step."""

import dspy

from search import program_api as api

IDEA = "Describe, then tally how many of 20 imagined volunteers chose each answer (ten-line format, lines summing to 20); counts -> fractions by per-question division by the sum; zero-shot."


def instruction():
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Imagine that twenty Galaxy Zoo "
            "volunteers each looked at this image and answered ten questions about its shape. Volunteers often "
            "disagree, especially when the image is small, faint or unclear, so the twenty votes are usually split "
            "between several answers.\n\nWork in two steps. First write one short sentence, at most 30 words, "
            "describing what you can see: the overall shape, whether it looks like a smooth glow or shows a disk, "
            "spiral arms, a bar or a central bulge, anything unusual, and how clear the image is. Then write the "
            "ten answer lines, one per line, in exactly this format, where each N is how many of the twenty "
            "volunteers chose that answer, a whole number from 0 to 20, and the numbers on each line add up to "
            "20:\n" + lines + "\nFor a follow-up question, count as if all twenty volunteers had been asked it, "
            "as if the earlier answer that leads to it were true. Write nothing after the ten lines.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(instruction()))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))
