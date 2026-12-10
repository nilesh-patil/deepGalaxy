"""One short call per answer: 'what share of volunteers chose X?' answered with a single digit 0-9 (0 = none,
9 = all). The value is the expected value over the model's probabilities of the ten digit tokens (scale d/9),
then each question's values are divided by their sum and clipped. No optimisation step; all ten questions are
asked so no scored question is skipped."""

import concurrent.futures

import dspy

from search import program_api as api

IDEA = "Expected value over digit-token probabilities (0-9 share scale), one 1-token call per answer, per-question normalised; graded fractions from a greedy small model."

DIGITS = [str(d) for d in range(10)]

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no features, does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd (ring, lens, disturbance, merger, dust lane)?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "bulge-shape": "Does the edge-on galaxy have a bulge at its centre, and what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def instruction(question, answer):
    answers = ", ".join(api.QUESTIONS[question])
    hint = HINTS.get(question, "")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked the "
            f"question '{question}'. {hint} The possible answers were: {answers}. Volunteers often disagree. "
            f"Estimate what share of the volunteers chose the answer '{answer}'. Reply with a single digit only, "
            "from 0 to 9: 0 means none of them, 9 means all of them, and each step is about 11 percent "
            "(for example 2 is about 22 percent, 5 about 56 percent, 7 about 78 percent).")


def _key(question, answer):
    return question + "__" + answer


def unwrap(probs):
    if isinstance(probs, dict):
        for name in ("probabilities", "probs"):
            inner = probs.get(name)
            if isinstance(inner, dict):
                return inner
        return probs
    return {}


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {}
        for q, answers in api.QUESTIONS.items():
            for a in answers:
                self.ask[_key(q, a)] = dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a)))

    def read(self, question, answer, image):
        probs = unwrap(api.ask_probabilities(self.ask[_key(question, answer)], image, DIGITS, max_tokens=2))
        total, ev = 0.0, 0.0
        for d, tok in enumerate(DIGITS):
            p = probs.get(tok)
            if isinstance(p, (int, float)) and p > 0:
                total += p
                ev += p * d
        if total <= 0:
            return api.NO_VALUE
        return ev / total / 9.0

    def forward(self, image):
        jobs = [(q, a) for q, answers in api.QUESTIONS.items() for a in answers]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            got = list(ex.map(lambda qa: self.read(qa[0], qa[1], image), jobs))
        found = {}
        i = 0
        for q, answers in api.QUESTIONS.items():
            found[q] = got[i:i + len(answers)]
            i += len(answers)
        return api.result(api.clip(api.normalise(api.values(found))))
