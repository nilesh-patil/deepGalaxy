"""One short request per answer, asked only where the tree reaches it (the children of each question's leading
answer). Each request asks how many of 9 imagined volunteers chose that answer and wants a single digit. The value
read is the expected value over the model's probabilities for the digit tokens 0-9 (first written token). Each
question's values are then divided by their sum and clipped. A question with an unread answer is left without
values. The six-way arm-count question is not asked, to keep the number of calls inside the time limit. No
optimisation step."""

import dspy

from search import program_api as api

IDEA = "Per-answer 'how many of 9 volunteers' requests read as the expected value over digit-token probabilities, normalised per question, tree walked along the leading answer."

DIGITS = [str(d) for d in range(10)]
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


def instruction(question, answer):
    text = DESCRIBE.get(question, f"the Galaxy Zoo question '{question}'.")
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "
            f"The volunteers were asked: {text} The possible answers were: {answers}. "
            "Volunteers often disagree with each other, especially when the galaxy is small or faint. "
            f"Imagine 9 volunteers looked at this image. How many of the 9 answered '{answer}'? "
            "Reply with a single digit from 0 to 9 and nothing else.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {}
        for q, answers in api.QUESTIONS.items():
            for a in answers:
                self.ask[f"{q}:{a}"] = dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a)))

    def expected(self, question, answer, image):
        try:
            probs = api.ask_probabilities(self.ask[f"{question}:{answer}"], image, DIGITS, max_tokens=1)
        except Exception:
            return api.NO_VALUE
        total, weight = 0.0, 0.0
        for d in DIGITS:
            p = probs.get(d) if probs else None
            if p is None:
                continue
            total += int(d) * p
            weight += p
        if weight <= 0:
            return api.NO_VALUE
        return total / weight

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
                vals = [self.expected(q, a, image) for a in answers]
                if all(v is not None for v in vals):
                    found[q] = vals
                    best = max(range(len(answers)), key=lambda i: vals[i])
                    follow = [answers[best]]
            for a in follow:
                todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))
