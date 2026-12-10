"""Thirty short calls per galaxy, one per answer. Each call shows the image, says which Galaxy Zoo question it is
about and which volunteers were asked it, and asks for the tens digit of the percentage of volunteers who chose
one answer. The value of the answer is the expected digit over the probabilities of the ten digit tokens. Times
ten, that is a percentage, which is turned into a fraction. Each question's values are divided by their sum and
clipped. There is no optimisation step: this file measures the graded digit readout on its own."""

import string
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "One call per answer (30) asking for the tens digit of its vote share; value = expected digit over the ten digit-token probabilities (as a percentage), normalised per question; no optimiser."

DIGITS = list(string.digits)

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features "
                          "or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the galaxy (a ring, lens, dust lane, irregular shape, "
                     "merger or disturbance)?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "bulge-shape": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}

DESC = {
    "smooth-or-featured": {"smooth": "smooth and rounded, no sign of a disk or features",
                           "featured-or-disk": "shows features or a disk",
                           "artifact": "a star or an image artifact, not a galaxy"},
    "disk-edge-on": {"yes": "a disk seen exactly edge-on", "no": "not edge-on"},
    "has-spiral-arms": {"yes": "spiral arms are visible", "no": "no spiral arms"},
    "bar": {"yes": "a bar through the centre", "no": "no bar"},
    "bulge-size": {"no": "no bulge", "no-bulge": "no bulge", "just-noticeable": "a just noticeable bulge",
                   "obvious": "an obvious bulge", "dominant": "a dominant bulge"},
    "something-odd": {"yes": "something odd is present", "no": "nothing odd"},
    "how-rounded": {"round": "completely round", "completely-round": "completely round",
                    "in-between": "in between round and cigar-shaped", "cigar-shaped": "cigar-shaped, long and thin"},
    "bulge-shape": {"round": "a rounded bulge", "rounded": "a rounded bulge", "boxy": "a boxy bulge",
                    "no-bulge": "no bulge", "none": "no bulge"},
    "spiral-winding": {"tight": "tightly wound arms", "medium": "medium wound arms", "loose": "loosely wound arms"},
    "spiral-arm-count": {"1": "one arm", "2": "two arms", "3": "three arms", "4": "four arms",
                         "more-than-4": "more than four arms", "cant-tell": "the number of arms cannot be told"},
}


def describe(question, answer):
    return DESC.get(question, {}).get(answer, answer)


def context_of(question):
    parents = [(q, a) for (q, a), follow in api.FOLLOW_UP.items() if question in follow]
    if not parents:
        return "Every volunteer was asked this question."
    said = " or ".join(f"'{describe(q, a)}' to the question '{q}'" for q, a in parents)
    return f"This question was asked only of volunteers who had answered {said}; give the share among them."


def instruction(question, answer):
    options = "; ".join(f"{b} ({describe(question, b)})" for b in api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{HINTS.get(question, question)} The possible answers were: {options}. {context_of(question)}\n"
            f"Look closely at this image and estimate what percentage of those volunteers answered '{answer}' "
            f"({describe(question, answer)}). Reply with a single digit only: the tens digit of that percentage, "
            "from 0 (under 10 percent) through 5 (about half) to 9 (90 percent or more).")


def key_of(question, answer):
    return f"{question}/{answer}"


def expected_fraction(probs):
    """Expected tens digit over the digit-token probabilities -> percentage -> fraction; None if no digit."""
    if not isinstance(probs, dict):
        return api.NO_VALUE
    total, weighted = 0.0, 0.0
    for d in DIGITS:
        p = probs.get(d)
        if isinstance(p, (int, float)) and p > 0:
            total += p
            weighted += p * int(d)
    if total <= 0:
        return api.NO_VALUE
    percent = 10.0 * weighted / total
    return percent / 100.0


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {key_of(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a)))
                    for q, a in api.ANSWERS}
        self.parallel = True

    def one(self, lm, qa, image):
        q, a = qa
        if lm is None:
            probs = api.ask_probabilities(self.ask[key_of(q, a)], image, DIGITS, max_tokens=2)
        else:
            with dspy.context(lm=lm):
                probs = api.ask_probabilities(self.ask[key_of(q, a)], image, DIGITS, max_tokens=2)
        return expected_fraction(probs)

    def forward(self, image):
        if self.parallel:
            lm = dspy.settings.lm
            with ThreadPoolExecutor(max_workers=10) as ex:
                vals = list(ex.map(lambda qa: self.one(lm, qa, image), api.ANSWERS))
        else:
            vals = [self.one(None, qa, image) for qa in api.ANSWERS]
        return api.result(api.clip(api.normalise(vals)))
