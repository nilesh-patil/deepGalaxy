"""One short greedy call per question, all ten questions asked for every galaxy. The model answers with one word
naming an answer, and the program reads the model's probabilities for the first token of that word. Each
answer's fraction is the probability of its word (summed over the capitalised and lower-case spellings of the
same word), and the question's values are divided by their sum. Nothing is fitted and there is no optimisation
step: it measures whether the model's own answer-token probabilities carry the galaxy's vote fractions."""

import dspy

from search import program_api as api

IDEA = ("One call per question with a one-word answer; fractions are the model's first-token probabilities of "
        "the answer words, divided by their sum per question; no optimisation step.")

# Plain wording of each question for a small model, and one short word per answer (falls back to the answer name).
WORDING = {
    "smooth-or-featured": "Is this galaxy simply smooth and rounded with no features, does it show features or a disk, or is it a star or image artifact rather than a galaxy?",
    "disk-edge-on": "Is this galaxy a flat disk seen exactly edge-on?",
    "has-spiral-arms": "Does this galaxy show any sign of spiral arms?",
    "bar": "Is there a straight bar running through the centre of this galaxy?",
    "bulge-size": "How prominent is the bright central bulge of this galaxy compared with the rest of it?",
    "something-odd": "Is there anything odd about this galaxy, such as a ring, a merger, a dust lane or a disturbed shape?",
    "how-rounded": "How rounded is this smooth galaxy: completely round, in between, or cigar-shaped?",
    "bulge-shape": "This galaxy is seen edge-on. Does it have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms of this galaxy appear?",
    "spiral-arm-count": "How many spiral arms does this galaxy have?",
}
WORDS = {
    ("smooth-or-featured", "smooth"): "smooth",
    ("smooth-or-featured", "featured-or-disk"): "features",
    ("smooth-or-featured", "artifact"): "star",
    ("bulge-size", "dominant"): "dominant",
    ("bulge-size", "obvious"): "obvious",
    ("bulge-size", "just-noticeable"): "small",
    ("bulge-size", "no"): "none",
    ("how-rounded", "round"): "round",
    ("how-rounded", "in-between"): "oval",
    ("how-rounded", "cigar"): "cigar",
    ("bulge-shape", "round"): "round",
    ("bulge-shape", "boxy"): "boxy",
    ("bulge-shape", "no-bulge"): "none",
    ("spiral-arm-count", "1"): "one",
    ("spiral-arm-count", "2"): "two",
    ("spiral-arm-count", "3"): "three",
    ("spiral-arm-count", "4"): "four",
    ("spiral-arm-count", "more-than-4"): "many",
    ("spiral-arm-count", "cant-tell"): "unclear",
}


def word(question, answer):
    return WORDS.get((question, answer), answer.replace("-", " "))


def instructions(question):
    words = [word(question, a) for a in api.QUESTIONS[question]]
    text = WORDING.get(question, f"Galaxy Zoo question '{question}'.")
    listed = ", ".join(words[:-1]) + " or " + words[-1] if len(words) > 1 else words[0]
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. " + text +
            f" Answer with exactly one word: {listed}.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        variants = {}
        for a in api.QUESTIONS[question]:
            w = word(question, a)
            variants[a] = [w, w.capitalize()]
        options = []
        for a in api.QUESTIONS[question]:
            for v in variants[a]:
                if v not in options:
                    options.append(v)
        probs = api.ask_probabilities(self.ask[question], image, options) or {}
        vals = []
        for a in api.QUESTIONS[question]:
            found = [probs.get(v) for v in variants[a]]
            found = [p for p in found if isinstance(p, (int, float))]
            vals.append(sum(found) if found else api.NO_VALUE)
        return vals

    def forward(self, image):
        found = {q: self.read(q, image) for q in api.QUESTIONS}
        return api.result(api.clip(api.normalise(api.values(found))))
