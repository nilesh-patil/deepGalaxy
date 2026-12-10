"""Two stages per galaxy. First, one greedy call asks the model to describe the galaxy briefly (shape,
edge-on streak, arms, bar, bulge, star or artifact). Then one short call per answer for the questions at the
top of the tree (breadth-first, whole questions, at most fourteen answers). Each sees the image and the
description as an input field, and asks how many tens of percent of volunteers chose that answer, as a single
digit. The value is the expected value over the digit-token probabilities (digit d = d*10 percent, as a
fraction), each question divided by its sum and clipped. Conditioning on the model's own description aims to
break the collapse to one prior seen so far. Unread places stay empty. No optimisation step."""

import dspy

from search import program_api as api

IDEA = "Describe-then-answer: a free-text description call, then per-answer single-digit calls (image + description) read as expected value over digit-token probabilities; ~14 answers."

MAX_ANSWER_CALLS = 14
MAX_DESCRIPTION_CHARS = 600
DIGITS = [str(d) for d in range(10)]
DIGIT_VALUE = {str(d): d * 10 / 100 for d in range(10)}

DESCRIBE = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Describe what you see in at most two "
            "short sentences: is it smooth and featureless or does it show structure; is it round, elongated, or a "
            "thin edge-on streak; are there spiral arms, a bar, a bright central bulge, clumps; or is it just a star "
            "or an image artifact?")

QTEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk, or does it have features "
                          "or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge, compared with the rest of the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre? If so, what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "merging": "Is the galaxy merging or disturbed?",
}

AHINT = {
    "smooth-or-featured:smooth": "smooth and rounded, no features",
    "smooth-or-featured:featured-or-disk": "shows features or a disk such as arms, a bar, clumps or an edge-on disk",
    "smooth-or-featured:artifact": "a star or image artifact, not a galaxy",
    "disk-edge-on:yes": "a flat disk seen exactly edge-on, a thin streak of light",
    "disk-edge-on:no": "not seen edge-on",
    "has-spiral-arms:yes": "spiral arms are visible",
    "has-spiral-arms:no": "no spiral arms",
    "bar:yes": "a straight bar runs through the centre",
    "bar:no": "no bar",
}


def tree_order():
    order, todo = [], [api.FIRST_QUESTION]
    while todo:
        q = todo.pop(0)
        if q in order or q not in api.QUESTIONS:
            continue
        order.append(q)
        for a in api.QUESTIONS[q]:
            todo += list(api.FOLLOW_UP.get((q, a), ()))
    return order + [q for q in api.QUESTIONS if q not in order]


def chosen_questions():
    out, total = [], 0
    for q in tree_order():
        k = len(api.QUESTIONS[q])
        if total + k > MAX_ANSWER_CALLS:
            continue
        out.append(q)
        total += k
    return out


def key(q, a):
    return q + "::" + a


def instructions(q, a, with_description):
    answers = ", ".join(api.QUESTIONS[q])
    hint = AHINT.get(key(q, a))
    label = f"'{a}'" + (f" ({hint})" if hint else "")
    seen = (" The description field holds what you noted about this galaxy when you first looked at it; use it."
            if with_description else "")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers."
            + seen + f" Volunteers were asked: {QTEXT.get(q, q)} The possible answers were: {answers}. "
            f"Estimate what share of volunteers chose the answer {label} for this particular galaxy, in tens of "
            "percent: 0 means almost nobody, 5 means about half, 9 means nearly everyone. "
            "Reply with a single digit from 0 to 9 and nothing else.")


def answer_signature():
    try:
        sig = api.GalaxyVotes.append(
            "description", dspy.InputField(desc="your own short description of the galaxy"), type_=str)
        return sig, True
    except Exception:
        return api.GalaxyVotes, False


def table_of(reply):
    t = reply if isinstance(reply, dict) else {}
    for name in ("probabilities", "probs"):
        if isinstance(t.get(name), dict):
            t = t[name]
    return t


def number(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def expected(reply, scale):
    t = table_of(reply)
    num, den = 0.0, 0.0
    for option, value in scale.items():
        p = number(t.get(option))
        if p is None or p < 0:
            continue
        num += p * value
        den += p
    return num / den if den > 0 else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.describe = dspy.Predict(api.GalaxyVotes.with_instructions(DESCRIBE))
        sig, self.with_description = answer_signature()
        self.questions = chosen_questions()
        self.ask = {key(q, a): dspy.Predict(sig.with_instructions(instructions(q, a, self.with_description)))
                    for q in self.questions for a in api.QUESTIONS[q]}

    def forward(self, image):
        extra = {}
        if self.with_description:
            text = api.ask(self.describe, image)
            text = " ".join(str(text or "").split())[:MAX_DESCRIPTION_CHARS]
            extra = {"description": text or "(none)"}
        found = {}
        for q in self.questions:
            found[q] = [expected(api.ask_probabilities(self.ask[key(q, a)], image, DIGITS, max_tokens=2, **extra),
                                 DIGIT_VALUE)
                        for a in api.QUESTIONS[q]]
        return api.result(api.clip(api.normalise(api.values(found))))
