"""One call per question, each a short multiple-choice question about the image. The reply is not parsed as
percentages: the model's probabilities for the first token of each answer word are read (the expected value
over answer tokens), divided by their sum per question and clipped. All ten questions are asked for every
galaxy, since probability readouts never rule out a branch; each follow-up question is worded as the
conditional question volunteers saw. No optimisation step: the program as written is the candidate."""

import dspy

from search import program_api as api

IDEA = "Ten one-word multiple-choice calls per galaxy, read as answer-token probabilities (expected value), normalised per question; no written percentages."


QUESTION_TEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk (smooth), does it show "
                          "features or a disk (featured-or-disk), or is it a star or an image defect rather "
                          "than a galaxy (artifact)?",
    "disk-edge-on": "Could this be a disk viewed edge-on (seen from the side, as a thin line or narrow ellipse)?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar, a straight elongated feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the image, such as a merger, a ring, a lens, dust lane or "
                     "disturbed shape?",
    "how-rounded": "How rounded is the smooth galaxy: completely round, in between, or cigar-shaped?",
    "bulge-shape": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}

LETTERS = "ABCDEFGH"


def parents(question):
    return [(q, a) for (q, a), follows in api.FOLLOW_UP.items() if question in follows]


def use_letters(answers):
    for a in answers:
        for b in answers:
            if a != b and (a.startswith(b) or b.startswith(a) or a[:3] == b[:3]):
                return True
    return False


def options_for(question):
    answers = list(api.QUESTIONS[question])
    if use_letters(answers):
        return [LETTERS[i] for i in range(len(answers))], True
    return answers, False


def instructions(question):
    answers = list(api.QUESTIONS[question])
    options, lettered = options_for(question)
    text = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers looked at it "
            "and answered questions about its shape.")
    context = parents(question)
    if context:
        text += " This question was asked after a volunteer answered " + " or ".join(
            f"'{a}' to '{q}'" for q, a in context) + "."
    text += f"\nQuestion ({question}): " + QUESTION_TEXT.get(question, question)
    if lettered:
        text += "\nAnswers:\n" + "\n".join(f"{o}) {a}" for o, a in zip(options, answers))
        text += "\nWhich answer did most volunteers choose? Reply with the letter only."
    else:
        text += "\nAnswers: " + ", ".join(answers)
        text += "\nWhich answer did most volunteers choose? Reply with the answer word only, exactly as written."
    return text


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q in api.QUESTIONS:
            options, _ = options_for(q)
            probs = api.ask_probabilities(self.ask[q], image, options)
            found[q] = [probs.get(o) for o in options]
        vals = api.normalise(api.values(found))
        return api.result(api.clip(vals))
