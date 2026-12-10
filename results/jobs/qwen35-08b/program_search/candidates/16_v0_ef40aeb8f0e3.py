"""Two short calls per answer for the questions at the top of the tree (at most twenty answers, so forty
calls per galaxy). The first asks whether a typical volunteer would choose the answer (expected value with
yes = 1, no = 0). The second asks whether a typical volunteer would reject that answer as wrong for this galaxy
(expected value with yes = 0, no = 1). A small model's tendency to say yes pushes the two readings in opposite
directions, so their plain mean cancels much of it. The answers of a question then compete on what the model
sees, not on how agreeable it is. Each question's values are divided by their sum and clipped. Unread places
stay empty. No optimisation step."""

import dspy

from search import program_api as api

IDEA = "Paired yes/no calls per answer (choose X? / reject X?) read as expected values over yes/no tokens with opposite scales, plain mean to cancel yes-bias; ~20 answers."

MAX_ANSWER_CALLS = 20
CHOOSE = {"yes": 1, "Yes": 1, "no": 0, "No": 0}
REJECT = {"yes": 0, "Yes": 0, "no": 1, "No": 1}
OPTIONS = list(CHOOSE)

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
    "smooth-or-featured::smooth": "smooth and rounded, no features",
    "smooth-or-featured::featured-or-disk": "shows features or a disk such as arms, a bar, clumps or an edge-on disk",
    "smooth-or-featured::artifact": "a star or image artifact, not a galaxy",
    "disk-edge-on::yes": "yes, it is a flat disk seen exactly edge-on, a thin streak of light",
    "disk-edge-on::no": "no, it is not seen edge-on",
    "has-spiral-arms::yes": "yes, spiral arms are visible",
    "has-spiral-arms::no": "no, there are no spiral arms",
    "bar::yes": "yes, a straight bar runs through the centre",
    "bar::no": "no, there is no bar",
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


def stem(q, a):
    answers = ", ".join(api.QUESTIONS[q])
    hint = AHINT.get(key(q, a))
    label = f"'{a}'" + (f" ({hint})" if hint else "")
    intro = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "
             f"They were asked: {QTEXT.get(q, q)} The possible answers were: {answers}. ")
    return intro, label


def choose_instructions(q, a):
    intro, label = stem(q, a)
    return (intro + f"Looking at this particular galaxy, would a typical volunteer choose the answer {label}? "
            "Reply with yes or no and nothing else.")


def reject_instructions(q, a):
    intro, label = stem(q, a)
    return (intro + f"Looking at this particular galaxy, would a typical volunteer reject the answer {label} as "
            "wrong for it? Reply with yes or no and nothing else.")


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
        self.choose = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(choose_instructions(q, a)))
                       for q in self.questions for a in api.QUESTIONS[q]}
        self.reject = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(reject_instructions(q, a)))
                       for q in self.questions for a in api.QUESTIONS[q]}

    def forward(self, image):
        pos, neg = {}, {}
        for q in self.questions:
            pos[q] = [expected(api.ask_probabilities(self.choose[key(q, a)], image, OPTIONS, max_tokens=2), CHOOSE)
                      for a in api.QUESTIONS[q]]
            neg[q] = [expected(api.ask_probabilities(self.reject[key(q, a)], image, OPTIONS, max_tokens=2), REJECT)
                      for a in api.QUESTIONS[q]]
        both = api.mean([api.values(pos), api.values(neg)])
        return api.result(api.clip(api.normalise(both)))
