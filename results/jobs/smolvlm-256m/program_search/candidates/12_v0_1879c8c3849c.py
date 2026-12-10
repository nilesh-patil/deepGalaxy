"""One short greedy call per answer for the four upper questions of the tree (smooth-or-featured, disk-edge-on,
has-spiral-arms, bar): nine calls per galaxy. Each call asks what share of volunteers gave one answer, as a
single digit where the digit d stands for 10*d percent. The program reads the model's probabilities for the
first token over the ten digits. The value is the expected percentage over those probabilities, turned into a
fraction. Each question's values are then divided by their sum and clipped. An expected value over a spread of
digits is soft by nature, unlike the first-token probability of an answer word, which a small model puts almost
entirely on one word. Questions not asked stay without a value. No optimisation step."""

import dspy

from search import program_api as api

IDEA = ("Per-answer share asked as one digit (d = 10*d percent); value = expected percentage over the digit-token "
        "probabilities; nine calls for the four upper questions, normalised per question; no optimisation step.")

DIGITS = [str(d) for d in range(10)]

QUESTION_TEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
}

ANSWER_TEXT = {
    ("smooth-or-featured", "smooth"): "smooth and rounded, with no features",
    ("smooth-or-featured", "featured-or-disk"): "showing features or a disk",
    ("smooth-or-featured", "artifact"): "a star or image artifact, not a galaxy",
    ("disk-edge-on", "yes"): "yes, a disk seen edge-on",
    ("disk-edge-on", "no"): "no, not seen edge-on",
    ("has-spiral-arms", "yes"): "yes, spiral arms are visible",
    ("has-spiral-arms", "no"): "no spiral arms",
    ("bar", "yes"): "yes, there is a bar",
    ("bar", "no"): "no bar",
}

ASKED = [(q, a) for q in QUESTION_TEXT for a in api.QUESTIONS[q]]


def instructions(question, answer):
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{QUESTION_TEXT[question]} What share of the volunteers answered: {ANSWER_TEXT[(question, answer)]}? "
            "Answer with a single digit from 0 to 9: 0 means none of them, 1 means about 10 percent, 2 about 20 "
            "percent, and so on up to 9 for 90 percent or more.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.asks = [dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a))) for q, a in ASKED]

    def share(self, predictor, image):
        try:
            probs = api.ask_probabilities(predictor, image, DIGITS, max_tokens=2) or {}
        except Exception:
            return api.NO_VALUE
        num, den = 0.0, 0.0
        for d in DIGITS:
            p = probs.get(d)
            if isinstance(p, (int, float)) and p > 0:
                num += p * 10 * int(d)
                den += p
        if den <= 0:
            return api.NO_VALUE
        return (num / den) / 100.0

    def forward(self, image):
        found = {q: [] for q in QUESTION_TEXT}
        for (q, a), predictor in zip(ASKED, self.asks):
            found[q].append(self.share(predictor, image))
        return api.result(api.clip(api.normalise(api.values(found))))
