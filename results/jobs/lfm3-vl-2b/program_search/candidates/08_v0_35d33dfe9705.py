"""One short call per answer (30 per galaxy, every question asked). Each asks how many of ten Galaxy Zoo
volunteers chose that answer, as a single digit. The program reads the model's probabilities for the digits
0-9 as the first reply token. The value is the expected number of volunteers out of ten, read as a fraction
(d volunteers of ten = d * 10 percent -> d / 10), taken over the digit tokens. Each question's values are
divided by their sum and clipped. No optimisation step.

The greedy written number collapses to the same answer for every galaxy. The expectation over the whole
digit distribution moves with the model's uncertainty for each galaxy.
"""

import dspy

from search import program_api as api

IDEA = ("Per answer, 'how many of ten volunteers chose it' as one digit; the value is the expected digit over the "
        "0-9 token probabilities as tens of percent, divided by its sum per question, clipped; no optimisation step.")

DIGITS = [str(d) for d in range(10)]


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
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            f"Ten Galaxy Zoo volunteers were asked '{nice(question)}' with the possible answers {answers}."
            f"{context(question)} Volunteers often disagree when a galaxy is unclear.\n"
            f"Judging from this image, how many of the ten volunteers answered '{nice(answer)}'? "
            "Reply with a single digit from 0 to 9 (9 means nine or all ten), nothing else.")


def expected_fraction(probs):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    weight, mass = 0.0, 0.0
    for d in DIGITS:
        p = probs.get(d)
        if isinstance(p, (int, float)):
            weight += int(d) * float(p)
            mass += float(p)
    if mass <= 0:
        return api.NO_VALUE
    return (weight / mass) * 10.0 / 100.0


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.per_answer = {}
        for q, a in api.ANSWERS:
            self.per_answer[q + "__" + a] = dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a)))

    def forward(self, image):
        found = {q: [] for q in api.QUESTIONS}
        for q, a in api.ANSWERS:
            probs = api.ask_probabilities(self.per_answer[q + "__" + a], image, DIGITS, max_tokens=2)
            found[q].append(expected_fraction(probs))
        return api.result(api.clip(api.normalise(api.values(found))))
