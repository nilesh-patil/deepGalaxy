"""One short call per question. The model is asked which answer most volunteers chose and replies with one
letter. The probability of each answer's letter is read as that answer's vote fraction. Each question's values
are divided by their sum and clipped. A letter the helper gives no probability for stays without a value.
There is no optimisation step: this file tests the readout, not the prompt search."""

import string

import dspy

from search import program_api as api

IDEA = "Ten one-letter multiple-choice calls per galaxy; each answer's first-token probability is its fraction (normalised per question); no optimiser."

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


def letters_of(question):
    return list(string.ascii_uppercase[:len(api.QUESTIONS[question])])


def instructions(question):
    lines = "\n".join(f"{letter}) {answer}"
                      for letter, answer in zip(letters_of(question), api.QUESTIONS[question]))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{HINTS.get(question, question)}\nThe possible answers were:\n{lines}\n"
            "Which answer did most volunteers choose? Reply with the single capital letter of that answer "
            "and nothing else.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q in api.QUESTIONS:
            letters = letters_of(q)
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=2)
            if not isinstance(probs, dict):
                probs = {}
            found[q] = [probs.get(letter) for letter in letters]
        return api.result(api.clip(api.normalise(api.values(found))))
