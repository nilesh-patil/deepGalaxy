"""One short greedy call per answer. The model is shown the image and one plain statement about the galaxy (for
example "the galaxy shows spiral arms"), and answers with a single digit from 0 (not at all) to 9 (perfectly).
The program reads the model's probabilities for the ten digit tokens, and the answer's value is the expected
digit under them. A question's values are divided by their sum, so only the relative ratings matter, and the
model's general leaning toward high or low digits cancels out. This aims to give graded values in place of the
near-0/1 word probabilities of the one-word reading.

The tree is walked along the answer with the highest rating. The four- and six-answer questions (bulge size,
spiral winding, arm count) are not asked, to keep the calls per galaxy near ten; the walk passes through them to
the questions that follow, and their places stay without a value."""

import dspy

from search import program_api as api

IDEA = ("One call per answer: the model rates a plain statement 0-9; value = expected digit over digit-token "
        "probabilities, divided by the question's sum; tree walked along the highest-rated answer.")

DIGITS = [str(d) for d in range(10)]
SKIP = ("bulge-size", "spiral-winding", "spiral-arm-count")

STATEMENTS = {
    ("smooth-or-featured", "smooth"): "the galaxy looks simply smooth and rounded, with no disk, arms or other features",
    ("smooth-or-featured", "featured-or-disk"): "the galaxy shows features such as a disk, spiral arms, a bar or clumps",
    ("smooth-or-featured", "artifact"): "the image shows a star or an image artifact rather than a galaxy",
    ("disk-edge-on", "yes"): "the galaxy is a flat disk seen exactly edge-on, like a thin line or needle",
    ("disk-edge-on", "no"): "the galaxy is not seen edge-on; it is seen face-on or tilted",
    ("has-spiral-arms", "yes"): "the galaxy shows spiral arms",
    ("has-spiral-arms", "no"): "the galaxy shows no spiral arms",
    ("bar", "yes"): "a straight bar runs through the centre of the galaxy",
    ("bar", "no"): "there is no bar through the centre of the galaxy",
    ("something-odd", "yes"): "there is something odd about the galaxy, such as a ring, a merger, a dust lane or a disturbed shape",
    ("something-odd", "no"): "there is nothing odd about the galaxy",
    ("how-rounded", "round"): "the galaxy is completely round",
    ("how-rounded", "in-between"): "the galaxy is oval, in between round and cigar-shaped",
    ("how-rounded", "cigar"): "the galaxy is long and thin like a cigar",
    ("bulge-shape", "round"): "the edge-on galaxy has a rounded bulge at its centre",
    ("bulge-shape", "boxy"): "the edge-on galaxy has a boxy bulge at its centre",
    ("bulge-shape", "no-bulge"): "the edge-on galaxy has no bulge at its centre",
}


def statement(question, answer):
    return STATEMENTS.get((question, answer),
                          f"Galaxy Zoo volunteers would answer '{answer}' to the question '{question}'")


def instructions(question, answer):
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. How well does this statement describe "
            f"the galaxy in the image? Statement: {statement(question, answer)}. Answer with a single digit from 0 "
            "to 9, where 0 means not at all and 9 means perfectly.")


def key(question, answer):
    return f"{question}={answer}"


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.rate = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a)))
                     for q in api.QUESTIONS if q not in SKIP for a in api.QUESTIONS[q]}

    def rating(self, question, answer, image):
        probs = api.ask_probabilities(self.rate[key(question, answer)], image, DIGITS, max_tokens=1) or {}
        num, den = 0.0, 0.0
        for d in DIGITS:
            p = probs.get(d)
            if isinstance(p, (int, float)) and p > 0:
                num += int(d) * p
                den += p
        return num / den if den > 0 else api.NO_VALUE

    def forward(self, image):
        found, todo, seen = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in seen or q not in api.QUESTIONS:
                continue
            seen.add(q)
            answers = api.QUESTIONS[q]
            if q in SKIP:
                for a in answers:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in seen]
                continue
            vals = [self.rating(q, a, image) for a in answers]
            found[q] = vals
            read = [v for v in vals if v is not None]
            if not read:
                continue
            top = max(read)
            for a, v in zip(answers, vals):
                if v is not None and v == top:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in seen]
        return api.result(api.clip(api.normalise(api.values(found))))
