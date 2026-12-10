"""One call per question for all ten questions, each a lettered multiple choice. The model's probability for the
first token of its reply, read at each answer letter, is taken as that answer's vote fraction. Each question's
values are divided by their sum. There is no optimisation step.

The idea: a small model writes round, overconfident percentages (0, 50, 100). Its token probabilities over the
answer letters may follow how a crowd of volunteers splits more closely. Every question is asked, so no scored
question is left without a value."""

import dspy

from search import program_api as api

IDEA = ("One call per question for all ten questions, a lettered multiple choice; the fractions are the model's "
        "probabilities of the answer letters (divided by their sum), no optimisation step.")

LETTERS = "ABCDEFGHIJ"

ASKED = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk; does it show features "
                          "or a disk; or is it a star or an image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on (a thin streak or lens shape seen from the side)?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a bar (a straight elongated feature) running through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge (the bright round centre) compared with the rest of the galaxy?",
    "how-rounded": "How rounded is the galaxy: completely round, in between, or cigar-shaped?",
    "edge-on-bulge": "Does the galaxy, seen edge-on, have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def instructions(question):
    answers = api.QUESTIONS[question]
    asked = ASKED.get(question, "'" + question + "'")
    options = "\n".join(LETTERS[i] + ") " + a for i, a in enumerate(answers))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            + asked + "\nThe possible answers were:\n" + options + "\n"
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
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q, answers in api.QUESTIONS.items():
            letters = [LETTERS[i] for i in range(len(answers))]
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=2)
            found[q] = [read(probs, letter) for letter in letters]
        return api.result(api.clip(api.normalise(api.values(found))))
