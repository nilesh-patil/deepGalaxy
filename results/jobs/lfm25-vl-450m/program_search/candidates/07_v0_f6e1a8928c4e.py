"""One call per answer (all 30, in parallel). Each asks what share of volunteers chose that one answer, as a
single digit 0-9 in tens of percent. The value is the expected value of the digit over the model's probabilities
for the digit tokens at the first written token: tens of percent, turned into a fraction. Each question's values
are then divided by their sum and clipped.

The earlier answer-word probabilities were near one-hot and the same for every galaxy. A digit scale read by its
expected value is graded by construction, so the model's uncertainty becomes the estimate. There is no
optimisation step.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "30 single-digit calls (one per answer, in parallel): share in tens of percent read as the expected value over the digit-token probabilities, normalised per question."

DIGITS = tuple(str(d) for d in range(10))

QUESTION_TEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk, or does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def instructions(question, answer):
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{text}' The possible answers were: {answers}. Looking at this galaxy, what share of the volunteers "
            f"answered '{answer}'? Reply with a single digit from 0 to 9 giving the share in tens of percent "
            "(0 means almost nobody, 5 means about half, 9 means nearly everyone), and nothing else.")


def expected_share(probs):
    pairs = [(int(d), p) for d, p in probs.items() if d in DIGITS and p is not None and p > 0]
    total = sum(p for _, p in pairs)
    if total <= 0:
        return api.NO_VALUE
    tens = sum(d * p for d, p in pairs) / total
    return tens * 10 / 100


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = [dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a))) for q, a in api.ANSWERS]

    def forward(self, image):
        lm = api.lm()

        def run(i):
            with dspy.context(lm=lm):
                try:
                    probs = api.ask_probabilities(self.ask[i], image, list(DIGITS), max_tokens=2)
                except Exception:
                    return api.NO_VALUE
            return expected_share(probs or {})

        with ThreadPoolExecutor(max_workers=len(self.ask)) as ex:
            vals = list(ex.map(run, range(len(self.ask))))
        return api.result(api.clip(api.normalise(vals)))
