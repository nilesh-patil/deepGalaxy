"""Four one-token calls per galaxy, each a lettered multiple choice for one of the questions that most galaxies
are scored on and that is visible in a small image: smooth-or-featured, disk-edge-on, has-spiral-arms and bar.
The model's probability for each answer letter, as the first token of its reply, is that answer's vote fraction.
Each question's values are divided by their sum and clipped. The other six questions are left without a value
(the scorer puts 1/k there). There is no optimisation step.

Why: the written percentages of the single ten-line call collapsed to a constant. Letter probabilities differ
from galaxy to galaxy. Ten such calls per galaxy were too slow to score. Four calls of one new token each should
fit within the scoring time."""

import dspy

from search import program_api as api

IDEA = ("Four one-token lettered multiple-choice calls (smooth-or-featured, disk-edge-on, has-spiral-arms, bar); "
        "fractions are the answer-letter probabilities divided by their sum; other questions left empty; no optimisation.")

LETTERS = "ABCDEFGHIJ"

ASKED_QUESTIONS = ("smooth-or-featured", "disk-edge-on", "has-spiral-arms", "bar")

WORDING = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features "
                          "or a disk, or is it a star or an image artifact?",
    "disk-edge-on": "Could this be a disk viewed exactly edge-on (a thin streak or lens shape seen from the side)?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a bar (a straight elongated bright feature) running through the centre of the galaxy?",
}

DESCRIBED = {
    ("smooth-or-featured", "smooth"): "smooth: a smooth, featureless, rounded or elliptical glow",
    ("smooth-or-featured", "featured-or-disk"): "featured-or-disk: shows a disk, arms, a bar, clumps or other features",
    ("smooth-or-featured", "artifact"): "artifact: a star, a satellite trail or a bad image, not a galaxy",
}


def instructions(question):
    answers = api.QUESTIONS[question]
    options = "\n".join(LETTERS[i] + ") " + DESCRIBED.get((question, a), a) for i, a in enumerate(answers))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            + WORDING.get(question, "'" + question + "'") + "\nThe possible answers were:\n" + options + "\n"
            "Which answer would a volunteer most likely choose for this galaxy? "
            "Reply with the letter of that answer only.")


def read(probs, letter):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    v = probs.get(letter)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return api.NO_VALUE


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in ASKED_QUESTIONS}

    def forward(self, image):
        found = {}
        for q in ASKED_QUESTIONS:
            letters = [LETTERS[i] for i in range(len(api.QUESTIONS[q]))]
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=1)
            found[q] = [read(probs, letter) for letter in letters]
        return api.result(api.clip(api.normalise(api.values(found))))
