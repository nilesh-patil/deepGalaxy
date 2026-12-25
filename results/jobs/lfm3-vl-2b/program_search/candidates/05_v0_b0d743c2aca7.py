"""One short call per answer (30 per galaxy, every question asked). Each call asks whether that answer fits
the galaxy and reads the model's probabilities for the first reply token. The value of the answer is the
expected value over the answer tokens (Yes = 1, No = 0). Each question's values are divided by their sum and
clipped. No optimisation step.

Written percentages and option letters both collapsed to a constant answer. A yes/no judgement is the most
natural question for a small vision-language model, and the probability of Yes is a continuous reading, so it
is the best chance of keeping per-galaxy information.
"""

import dspy

from search import program_api as api

IDEA = ("Per answer, one Yes/No call; the value is the expected value over the Yes/No token probabilities "
        "(Yes=1, No=0), divided by its sum per question, clipped; all questions asked; no optimisation step.")

YES = ("Yes", "yes")
NO = ("No", "no")

HINTS = {
    ("smooth-or-featured", "smooth"): "Smooth means a featureless blob of light that fades evenly outward, with no disk, arms or other structure.",
    ("smooth-or-featured", "featured-or-disk"): "Featured means it shows a disk, spiral arms, a bar, dust lanes, clumps or other structure.",
    ("smooth-or-featured", "artifact"): "Artifact means the image shows a star, a satellite trail or an image defect rather than a galaxy.",
    ("disk-edge-on", "yes"): "Edge-on means the disk is seen from the side, as a thin line or a narrow streak.",
    ("has-spiral-arms", "yes"): "Spiral arms are curved bright bands winding out from the centre.",
    ("bar", "yes"): "A bar is a straight elongated bright band through the centre.",
}


def nice(name):
    return name.replace("-", " ")


def parents(question):
    out = []
    for (pq, pa), follows in api.FOLLOW_UP.items():
        if question in follows:
            out.append((pq, pa))
    return out


def context(question):
    ps = parents(question)
    if not ps:
        return ""
    said = " or ".join(f"'{nice(a)}' to '{nice(p)}'" for p, a in ps)
    return f" This question was asked only of volunteers who had answered {said}."


def instruction(question, answer):
    answers = ", ".join(f"'{nice(x)}'" for x in api.QUESTIONS[question])
    hint = HINTS.get((question, answer), "")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            f"Galaxy Zoo volunteers were asked '{nice(question)}' with the possible answers {answers}."
            f"{context(question)} {hint}\n"
            f"Looking at this image, is '{nice(answer)}' the right answer? Reply with only Yes or No.")


def total(probs, options):
    got, seen = 0.0, False
    for o in options:
        p = probs.get(o)
        if isinstance(p, (int, float)):
            got += float(p)
            seen = True
    return got, seen


def yes_value(probs):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    y, ys = total(probs, YES)
    n, ns = total(probs, NO)
    if not (ys or ns) or y + n <= 0:
        return api.NO_VALUE
    return y / (y + n)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.per_answer = {}
        for q, a in api.ANSWERS:
            key = q + "__" + a
            self.per_answer[key] = dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a)))

    def forward(self, image):
        found = {q: [] for q in api.QUESTIONS}
        options = list(YES) + list(NO)
        for q, a in api.ANSWERS:
            predictor = self.per_answer[q + "__" + a]
            probs = api.ask_probabilities(predictor, image, options, max_tokens=2)
            found[q].append(yes_value(probs))
        return api.result(api.clip(api.normalise(api.values(found))))
