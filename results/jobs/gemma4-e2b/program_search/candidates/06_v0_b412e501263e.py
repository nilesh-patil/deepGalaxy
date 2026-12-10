"""Reading the model's probabilities for the tokens Yes and No (first written token). A yes/no question is one
request whose two values are P(Yes) and P(No). A question with more answers gets one request per answer ("would a
typical volunteer have chosen X?") whose value is P(Yes). Each question's values are then divided by their sum and
clipped. A question with an unread value is left without values. The tree is walked along the leading answer. The
six-way arm-count question is not asked, to keep the calls inside the time limit. No optimisation step."""

import dspy

from search import program_api as api

IDEA = "Yes/No token probabilities: one call per yes/no question, one per answer otherwise, normalised per question, tree walked along the leading answer."

OPTIONS = ["Yes", "No"]
NOT_ASKED = ("spiral-arm-count",)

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

HEAD = "This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "


def is_binary(question):
    return tuple(api.QUESTIONS[question]) == ("yes", "no")


def binary_instruction(question):
    text = DESCRIBE.get(question, f"Galaxy Zoo question '{question}'?")
    return HEAD + f"Question: {text} Answer as a typical volunteer would, with the single word Yes or No."


def answer_instruction(question, answer):
    text = DESCRIBE.get(question, f"the Galaxy Zoo question '{question}'.")
    answers = ", ".join(api.QUESTIONS[question])
    return (HEAD + f"The volunteers were asked: {text} The possible answers were: {answers}. "
            f"Would a typical volunteer have chosen the answer '{answer}' for this galaxy? "
            "Reply with the single word Yes or No.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {}
        for q, answers in api.QUESTIONS.items():
            if is_binary(q):
                self.ask[q] = dspy.Predict(api.GalaxyVotes.with_instructions(binary_instruction(q)))
            else:
                for a in answers:
                    self.ask[f"{q}:{a}"] = dspy.Predict(api.GalaxyVotes.with_instructions(answer_instruction(q, a)))

    def probs(self, key, image):
        try:
            p = api.ask_probabilities(self.ask[key], image, OPTIONS, max_tokens=1)
        except Exception:
            return api.NO_VALUE, api.NO_VALUE
        if not p:
            return api.NO_VALUE, api.NO_VALUE
        return p.get("Yes"), p.get("No")

    def read(self, question, image):
        if is_binary(question):
            yes, no = self.probs(question, image)
            return [yes, no]
        return [self.probs(f"{question}:{a}", image)[0] for a in api.QUESTIONS[question]]

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            answers = api.QUESTIONS[q]
            follow = list(answers)
            if q not in NOT_ASKED:
                vals = self.read(q, image)
                if all(v is not None for v in vals):
                    found[q] = vals
                    best = max(range(len(answers)), key=lambda i: vals[i])
                    follow = [answers[best]]
            for a in follow:
                todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))
