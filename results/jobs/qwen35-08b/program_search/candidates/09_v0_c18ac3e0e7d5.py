"""One short call per answer for the questions at the top of the tree (breadth-first from the first question,
whole questions only, at most twenty answers per galaxy). Each call asks how many tens of percent of
volunteers chose that one answer and to reply with a single digit 0-9. The program reads the model's
probabilities for the ten digit tokens (api.ask_probabilities) and takes the expected value (digit d = d*10
percent, turned into a fraction). So the value is a graded estimate, not the arg-max word that made earlier
answer-token candidates overconfident. Each question's values are divided by their sum and clipped.
Questions not asked and unread places stay without a value. No optimisation step."""

import dspy

from search import program_api as api

IDEA = "One call per answer asking a single digit (tens of percent), read as the expected value over digit-token probabilities; per-question normalised; ~20 answers covered."

MAX_ANSWER_CALLS = 20
DIGITS = [str(d) for d in range(10)]
DIGIT_VALUE = {str(d): d * 10 / 100 for d in range(10)}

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


def instructions(q, a):
    answers = ", ".join(api.QUESTIONS[q])
    hint = AHINT.get(key(q, a))
    label = f"'{a}'" + (f" ({hint})" if hint else "")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "
            f"They were asked: {QTEXT.get(q, q)} The possible answers were: {answers}. "
            f"Look at this particular galaxy and estimate what share of volunteers chose the answer {label}, "
            "in tens of percent: 0 means almost nobody, 5 means about half, 9 means nearly everyone. "
            "Reply with a single digit from 0 to 9 and nothing else.")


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
        self.questions = chosen_questions()
        self.ask = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a)))
                    for q in self.questions for a in api.QUESTIONS[q]}

    def forward(self, image):
        found = {}
        for q in self.questions:
            found[q] = [expected(api.ask_probabilities(self.ask[key(q, a)], image, DIGITS, max_tokens=2), DIGIT_VALUE)
                        for a in api.QUESTIONS[q]]
        return api.result(api.clip(api.normalise(api.values(found))))
