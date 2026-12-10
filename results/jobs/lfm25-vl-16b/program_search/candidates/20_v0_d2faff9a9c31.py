"""Two readouts per galaxy, combined by a plain mean for each question, with no examples and no optimisation step.

(1) One short multiple-choice call per question (ten calls). The probabilities of the answer letters are read as
    the answers' values, divided by their sum.
(2) The stored ten-line call of the earlier prompt stage, read with the standard parser, each question divided by
    its sum.

For each question the program takes the plain mean of (1) and (2), divides by the sum and clips. A value missing
from one readout is the other readout's value; one missing from both stays without a value. The letter readout
follows the galaxy but is far too sure of itself. The ten-line readout barely moves but sits near realistic shares.
Their mean keeps the first's signal at softer, more realistic shares. Eleven calls per galaxy keep scoring short."""

import string
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Plain mean per question of ten letter-probability calls and the stored ten-line call (no examples, no optimiser): the steady ten-line reply softens the peaked letter probabilities."

LETTERS = string.ascii_uppercase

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
    return f"This question was asked only of volunteers who had answered {said}."


def letters_of(question):
    return list(LETTERS[:len(api.QUESTIONS[question])])


def letter_instruction(question):
    lines = "\n".join(f"{letter}) {b} ({describe(question, b)})"
                      for letter, b in zip(letters_of(question), api.QUESTIONS[question]))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{HINTS.get(question, question)} {context_of(question)}\nThe possible answers were:\n{lines}\n"
            "Look closely at this particular image. Which answer did most of those volunteers choose? "
            "Reply with the single capital letter of that answer and nothing else.")


def combine(line_vals, letter_vals):
    found = {}
    for q in api.QUESTIONS:
        sl = api.question_slice(q)
        parts = [list(line_vals[sl])]
        if letter_vals.get(q) is not None:
            parts.append(list(letter_vals[q]))
        found[q] = api.mean(parts)
    return api.clip(api.normalise(api.values(found)))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.lines = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(letter_instruction(q)))
                    for q in api.QUESTIONS}

    def letter_job(self, lm, question, image):
        letters = letters_of(question)
        with dspy.context(lm=lm):
            probs = api.ask_probabilities(self.ask[question], image, letters, max_tokens=2)
        if not isinstance(probs, dict):
            probs = {}
        raw = [probs.get(letter) for letter in letters]
        return list(api.normalise(api.values({question: raw}))[api.question_slice(question)])

    def line_job(self, lm, image):
        with dspy.context(lm=lm):
            reply = api.ask(self.lines, image)
        return api.normalise(api.parse(reply if isinstance(reply, str) else ""))

    def forward(self, image):
        lm = api.lm()
        questions = list(api.QUESTIONS)
        with ThreadPoolExecutor(max_workers=len(questions) + 1) as ex:
            line_future = ex.submit(self.line_job, lm, image)
            got = list(ex.map(lambda q: self.letter_job(lm, q, image), questions))
            line_vals = line_future.result()
        return api.result(combine(line_vals, dict(zip(questions, got))))
