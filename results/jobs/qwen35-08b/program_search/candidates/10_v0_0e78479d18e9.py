"""One short call per answer for the questions at the top of the tree (breadth-first, whole questions, at most
twenty answers per galaxy). Each call names the question and one of its answers and asks whether a typical
volunteer would choose that answer, replying yes or no. The value is the expected value over the answer
tokens (yes/Yes = 1, no/No = 0) from api.ask_probabilities. Each question's values are divided by their sum, so
answers compete by how plausible the model finds each. This avoids the first-token bias between multi-token
answer words that made the earlier single-call answer-token readout collapse. Unread places stay empty. No
optimisation step."""

import dspy

from search import program_api as api

IDEA = "One yes/no call per answer ('would a typical volunteer choose X?'), P(yes) as expected value over yes/no tokens, normalised per question; ~20 answers covered."

MAX_ANSWER_CALLS = 20
YES_NO = {"yes": 1, "Yes": 1, "no": 0, "No": 0}
OPTIONS = list(YES_NO)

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
    "disk-edge-on:yes": "yes, it is a flat disk seen exactly edge-on, a thin streak of light",
    "disk-edge-on:no": "no, it is not seen edge-on",
    "has-spiral-arms:yes": "yes, spiral arms are visible",
    "has-spiral-arms:no": "no, there are no spiral arms",
    "bar:yes": "yes, a straight bar runs through the centre",
    "bar:no": "no, there is no bar",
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
            f"Looking at this particular galaxy, would a typical volunteer choose the answer {label}? "
            "Reply with yes or no and nothing else.")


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
            found[q] = [expected(api.ask_probabilities(self.ask[key(q, a)], image, OPTIONS, max_tokens=2), YES_NO)
                        for a in api.QUESTIONS[q]]
        return api.result(api.clip(api.normalise(api.values(found))))
