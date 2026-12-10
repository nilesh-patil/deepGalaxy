"""One call per galaxy, as in the earlier stage, but the model is asked to look before it answers. It first writes
one short sentence on what it can see: the overall shape, whether it looks smooth or shows a disk, spiral arms, a
bar, a bulge, or anything unusual, and how clear the image is. Then it writes the ten answer lines. The stored
optimised prompt is kept as the base, and the two-step request is added after it. The added text also says that a
follow-up question's percentages are among the volunteers who were asked it, and that the votes are usually
split. The standard parser reads the ten lines from anywhere in the reply. Each question's values are divided by
their sum and clipped. No optimisation step: this measures describe-then-answer alone."""

import dspy

from search import program_api as api

IDEA = "Single call that first writes a one-sentence description of the visible features, then the ten lines (describe-then-answer), with conditional framing of follow-ups; no optimisation."


def instruction():
    base = api.stored_prompt() or api.SEED_INSTRUCTIONS
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return (base + "\n\nWork in two steps. First write one short sentence, at most 30 words, describing what you "
            "can see in this image: its overall shape, whether it looks like a smooth glow or shows a disk, spiral "
            "arms, a bar or a central bulge, anything unusual, and how clear the image is. Then, using what you "
            "described, write the ten answer lines, one per line, in exactly this format, each N a whole number "
            "from 0 to 100 and the numbers on each line adding up to 100:\n" + lines + "\nFor a follow-up "
            "question, give the percentages among the volunteers who were asked it, as if the earlier answer that "
            "leads to it were true. Volunteers often disagree, so the votes are usually split between the answers. "
            "Write nothing after the ten lines.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(instruction()))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))
