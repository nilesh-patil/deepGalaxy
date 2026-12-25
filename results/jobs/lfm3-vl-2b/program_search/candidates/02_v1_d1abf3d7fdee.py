"""One short call per question. The model answers with a single letter (A, B, C, ...), one letter per answer
of that question. The program reads the model's probabilities for the first token of the reply and uses the
probabilities of the option letters as the vote fractions, divided by their sum per question. No optimisation
step: it checks whether the token distribution carries more about each galaxy than written percentages do.
"""

import string

import dspy

from search import program_api as api

IDEA = ("One call per question; the vote fractions are the model's probabilities of the option letters "
        "(first reply token), divided by their sum per question, clipped; no optimisation step.")

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no features, does it show features or a disk, or is the image a star or an artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "merging": "Is the galaxy merging with another or disturbed by one?",
}


def letters(question):
    return [string.ascii_uppercase[i] for i in range(len(api.QUESTIONS[question]))]


def instructions(question):
    answers = api.QUESTIONS[question]
    hint = HINTS.get(question, "")
    lines = "\n".join(f"{l}) {a.replace('-', ' ')}" for l, a in zip(letters(question), answers))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. A Galaxy Zoo volunteer looked at it "
            f"and was asked: '{question.replace('-', ' ')}'. {hint}\n"
            f"The possible answers are:\n{lines}\n"
            "Which answer did the volunteer give? Reply with only the letter of the answer.")


def make_predictor(question):
    return dspy.Predict(api.GalaxyVotes.with_instructions(instructions(question)))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.q_smooth_or_featured = make_predictor("smooth-or-featured")
        self.q_disk_edge_on = make_predictor("disk-edge-on")
        self.q_has_spiral_arms = make_predictor("has-spiral-arms")
        self.q_bar = make_predictor("bar")
        self.q_bulge_size = make_predictor("bulge-size")
        self.q_how_rounded = make_predictor("how-rounded")
        self.q_edge_on_bulge = make_predictor("edge-on-bulge")
        self.q_spiral_winding = make_predictor("spiral-winding")
        self.q_spiral_arm_count = make_predictor("spiral-arm-count")
        self.q_merging = make_predictor("merging")

    def predictors_by_question(self):
        return {
            "smooth-or-featured": self.q_smooth_or_featured,
            "disk-edge-on": self.q_disk_edge_on,
            "has-spiral-arms": self.q_has_spiral_arms,
            "bar": self.q_bar,
            "bulge-size": self.q_bulge_size,
            "how-rounded": self.q_how_rounded,
            "edge-on-bulge": self.q_edge_on_bulge,
            "spiral-winding": self.q_spiral_winding,
            "spiral-arm-count": self.q_spiral_arm_count,
            "merging": self.q_merging,
        }

    def forward(self, image):
        by_question = self.predictors_by_question()
        found = {}
        for q in api.QUESTIONS:
            predictor = by_question.get(q)
            if predictor is None:
                continue
            opts = letters(q)
            probs = api.ask_probabilities(predictor, image, opts, max_tokens=4)
            vals = []
            for o in opts:
                p = probs.get(o) if isinstance(probs, dict) else None
                vals.append(float(p) if isinstance(p, (int, float)) else api.NO_VALUE)
            found[q] = vals
        return api.result(api.clip(api.normalise(api.values(found))))
