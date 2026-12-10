"""One short call per question (all ten asked, in parallel), reading the answer-token probabilities.

Each question gets its own instruction: the Galaxy Zoo wording, the condition under which it is asked (taken from
api.FOLLOW_UP), and the list of answers. The model is told to reply with one answer word. The probabilities of
the answer options at the first written token are the fractions; each question's values are divided by their sum.
Questions nobody was asked are not scored, so asking all ten removes any dependence on parent answers.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Ten one-word calls (one per question, in parallel), fractions read as answer-token probabilities and normalised per question."

QUESTION_TEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features or a disk, or is it a star or image artifact rather than a galaxy?",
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


def instructions(question):
    answers = api.QUESTIONS[question]
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    conds = [f"'{a}' to '{q}'" for (q, a), fs in api.FOLLOW_UP.items() if question in fs]
    cond = ""
    if conds:
        cond = " This question was asked only of galaxies that volunteers had answered " + " or ".join(conds) + "."
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{text}' ({question}).{cond} The possible answers are: {', '.join(answers)}. "
            "Reply with the single answer most volunteers chose, written exactly as listed, and nothing else.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        lm = dspy.settings.lm
        questions = list(api.QUESTIONS)

        def one(q):
            options = list(api.QUESTIONS[q])
            if lm is not None:
                with dspy.context(lm=lm):
                    probs = api.ask_probabilities(self.ask[q], image, options)
            else:
                probs = api.ask_probabilities(self.ask[q], image, options)
            return q, [probs.get(a) for a in options]

        with ThreadPoolExecutor(max_workers=len(questions)) as ex:
            found = dict(ex.map(one, questions))
        return api.result(api.clip(api.normalise(api.values(found))))
