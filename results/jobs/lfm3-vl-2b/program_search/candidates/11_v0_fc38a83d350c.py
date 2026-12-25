"""Token probabilities of Yes and No, asked as natural visual questions. A question whose answers are yes/no gets
one call: "Does this galaxy have a bar? Reply Yes or No". The probabilities of Yes and No, divided by their sum,
are that question's two values. Each answer of any other question gets one call with a plainly worded yes/no
question about what that answer means visually, e.g. "Is this image a star or an image defect rather than a
galaxy?". The value is the probability of Yes over Yes+No, then each question's values are divided by their sum
and clipped. Answers without a written question get a generic one. No optimisation step.

b0d743c2aca7 had the largest gap to its constant answer of all candidates: the Yes probability carries the
most about each galaxy. But its 'is <answer> the right answer to <question>?' wording put the level badly off,
especially for 'no' answers and for 'artifact'.
"""

import dspy

from search import program_api as api

IDEA = ("Natural yes/no visual questions: one call per yes/no question (P(Yes), P(No) as its two values), one "
        "plainly worded yes/no call per answer elsewhere; Yes probability, normalised per question.")

YES = ("Yes", "yes")
NO = ("No", "no")
OPTIONS = list(YES) + list(NO)

PREFIX = "This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre of the image."

BINARY = {
    "disk-edge-on": "Is this galaxy a flat disk seen exactly edge-on, so that it looks like a thin streak or a narrow line of light?",
    "has-spiral-arms": "Does this galaxy show spiral arms, curved bright bands winding out from its centre?",
    "bar": "Does this galaxy have a bar, a straight elongated bright band running through its centre?",
}

NATURAL = {
    ("smooth-or-featured", "smooth"): "Is this galaxy simply smooth, a featureless blob of light fading evenly outward from the centre, with no disk, spiral arms, bar, ring or clumps?",
    ("smooth-or-featured", "featured-or-disk"): "Does this galaxy show any features or a disk, such as spiral arms, a bar, a ring, dust lanes, clumps, or a flat disk (also one seen edge-on)?",
    ("smooth-or-featured", "artifact"): "Is the object at the centre not a galaxy at all, but a star, an image defect, a satellite trail, or nothing recognisable?",
    ("how-rounded", "round"): "Is this galaxy completely round, a circular blob?",
    ("how-rounded", "completely-round"): "Is this galaxy completely round, a circular blob?",
    ("how-rounded", "in-between"): "Is this galaxy oval, clearly elongated but not as long and thin as a cigar?",
    ("how-rounded", "cigar-shaped"): "Is this galaxy very elongated, long and thin like a cigar?",
    ("how-rounded", "cigar"): "Is this galaxy very elongated, long and thin like a cigar?",
    ("edge-on-bulge", "rounded"): "Does this edge-on galaxy have a rounded bulge bulging out at its centre?",
    ("edge-on-bulge", "boxy"): "Does this edge-on galaxy have a boxy, square-looking bulge at its centre?",
    ("edge-on-bulge", "none"): "Is this edge-on galaxy a thin line with no bulge at all at its centre?",
    ("bulge-shape", "rounded"): "Does this edge-on galaxy have a rounded bulge bulging out at its centre?",
    ("bulge-shape", "boxy"): "Does this edge-on galaxy have a boxy, square-looking bulge at its centre?",
    ("bulge-shape", "no-bulge"): "Is this edge-on galaxy a thin line with no bulge at all at its centre?",
    ("bulge-size", "dominant"): "Is the bright central bulge so big that it dominates the whole galaxy?",
    ("bulge-size", "large"): "Is the bright central bulge large compared with the rest of the galaxy?",
    ("bulge-size", "obvious"): "Is there an obvious bright central bulge?",
    ("bulge-size", "moderate"): "Is the bright central bulge of moderate size compared with the rest of the galaxy?",
    ("bulge-size", "small"): "Is the bright central bulge small compared with the rest of the galaxy?",
    ("bulge-size", "just-noticeable"): "Is the central bulge only just noticeable?",
    ("bulge-size", "none"): "Is there no central bulge at all?",
    ("bulge-size", "no"): "Is there no central bulge at all?",
    ("spiral-winding", "tight"): "Are the spiral arms tightly wound, wrapping closely around the centre?",
    ("spiral-winding", "medium"): "Are the spiral arms moderately wound, neither tight nor loose?",
    ("spiral-winding", "loose"): "Are the spiral arms loosely wound, opening out widely from the centre?",
    ("spiral-arm-count", "1"): "Does this galaxy have exactly one spiral arm?",
    ("spiral-arm-count", "2"): "Does this galaxy have exactly two spiral arms?",
    ("spiral-arm-count", "3"): "Does this galaxy have exactly three spiral arms?",
    ("spiral-arm-count", "4"): "Does this galaxy have exactly four spiral arms?",
    ("spiral-arm-count", "more-than-4"): "Does this galaxy have more than four spiral arms?",
    ("spiral-arm-count", "cant-tell"): "Are the spiral arms too faint or unclear to count?",
    ("merging", "none"): "Does this galaxy look undisturbed, with no sign of interacting or merging with another galaxy?",
    ("merging", "minor-disturbance"): "Does this galaxy show a slight disturbance, such as a mild asymmetry or a faint tidal feature?",
    ("merging", "major-disturbance"): "Is this galaxy strongly disturbed, with a heavily distorted shape or long tidal tails?",
    ("merging", "merger"): "Is this galaxy merging with another galaxy, two galaxies overlapping or joined together?",
}


def nice(name):
    return name.replace("-", " ")


def parents(question):
    return [(pq, pa) for (pq, pa), follows in api.FOLLOW_UP.items() if question in follows]


def context(question):
    ps = parents(question)
    if not ps:
        return ""
    said = " or ".join(f"the answer to '{nice(p)}' is '{nice(a)}'" for p, a in ps)
    return f" Treat it as a galaxy for which {said}."


def is_binary(question):
    return tuple(api.QUESTIONS[question]) == ("yes", "no")


def binary_instruction(question):
    text = BINARY.get(question)
    if text is None:
        text = f"Galaxy Zoo volunteers were asked '{nice(question)}'. Looking at this image, is the answer yes?"
    return PREFIX + context(question) + "\n" + text + "\nReply with only Yes or No."


def answer_instruction(question, answer):
    text = NATURAL.get((question, answer))
    if text is None:
        answers = ", ".join(f"'{nice(x)}'" for x in api.QUESTIONS[question])
        text = (f"Galaxy Zoo volunteers were asked '{nice(question)}' with the possible answers {answers}. "
                f"Looking at this image, does '{nice(answer)}' describe this galaxy?")
    return PREFIX + context(question) + "\n" + text + "\nReply with only Yes or No."


def key(question, answer):
    return question + "__" + answer


def total(probs, options):
    got = 0.0
    for o in options:
        p = probs.get(o)
        if isinstance(p, (int, float)):
            got += float(p)
    return got


def yes_no(probs):
    if not isinstance(probs, dict):
        return api.NO_VALUE, api.NO_VALUE
    y = total(probs, YES)
    n = total(probs, NO)
    if y + n <= 0:
        return api.NO_VALUE, api.NO_VALUE
    return y / (y + n), n / (y + n)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.binary = {q: dspy.Predict(api.GalaxyVotes.with_instructions(binary_instruction(q)))
                       for q in api.QUESTIONS if is_binary(q)}
        self.per_answer = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(answer_instruction(q, a)))
                           for q, a in api.ANSWERS if not is_binary(q)}

    def forward(self, image):
        found = {}
        for q, answers in api.QUESTIONS.items():
            if q in self.binary:
                y, n = yes_no(api.ask_probabilities(self.binary[q], image, OPTIONS, max_tokens=2))
                found[q] = [y, n]
            else:
                vals = []
                for a in answers:
                    y, _ = yes_no(api.ask_probabilities(self.per_answer[key(q, a)], image, OPTIONS, max_tokens=2))
                    vals.append(y)
                found[q] = vals
        return api.result(api.clip(api.normalise(api.values(found))))
