"""One call per question, asked only where the tree reaches it. Each request lists the answers as lettered
options and asks for a single letter; the model's probabilities for the option letters (first written token)
are read as the share of volunteers choosing each answer, divided by their sum. No optimisation step."""

import dspy

from search import program_api as api

IDEA = "Tree walk, one call per question, vote fractions read as the model's probabilities over lettered answer tokens (normalised), no written numbers."

LETTERS = "ABCDEFGH"

DESCRIBE = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it have features "
                          "or a disk, or is the image a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge, compared with the rest of the galaxy?",
    "how-rounded": "How rounded is it?",
    "bulge-shape": "Does the galaxy have a bulge at its centre? If so, what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "something-odd": "Is there anything odd about the galaxy?",
}


def instructions(question):
    answers = api.QUESTIONS[question]
    options = "\n".join(f"{LETTERS[i]}) {a}" for i, a in enumerate(answers))
    text = DESCRIBE.get(question, f"Galaxy Zoo question '{question}'.")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, shown to Galaxy Zoo volunteers. "
            f"They were asked: {text}\nOptions:\n{options}\n"
            "Which option would a typical volunteer choose? Answer with the single letter only.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        answers = api.QUESTIONS[question]
        options = [LETTERS[i] for i in range(len(answers))]
        probs = api.ask_probabilities(self.ask[question], image, options, max_tokens=2)
        return [probs.get(o) for o in options]

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = self.read(q, image)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or round(v * 100) > 0:   # follow every answer not ruled out at whole-percent level
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))
