"""Three kinds of call per galaxy, combined by a plain mean of calls.

(1) One greedy call with the stored stage-d prompt: all 30 values (standard parser, normalised per question).
(2) One yes/no call per answer for the questions at the top of the tree (at most sixteen answers), asking
whether a typical volunteer would choose that answer.
(3) One yes/no call per answer for the same answers, asking whether a plain visual statement about the image
is true (for example "a straight bar of light runs across the centre"). It never mentions volunteers, so the
reading depends on what the model sees rather than on what it thinks people say.

Both yes/no readings are the expected value over the yes/no answer tokens, normalised per question. The
program takes the plain mean of the three readings, then normalises per question and clips. Unread places
stay empty. No optimisation step; no constants."""

import dspy

from search import program_api as api

IDEA = "Plain mean of stored full reply, volunteer-phrased per-answer yes/no probabilities, and visual-statement true/false yes/no probabilities (~16 answers)."

MAX_ANSWER_CALLS = 16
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

STATEMENT = {
    "smooth-or-featured::smooth": "The galaxy is a smooth, featureless fuzzy blob of light, round or oval, with no "
                                  "disk, spiral arms, bar or clumps.",
    "smooth-or-featured::featured-or-disk": "The galaxy shows structure: a disk, spiral arms, a bar, clumps, or a "
                                            "thin edge-on disk.",
    "smooth-or-featured::artifact": "The image shows a star, a bright trail or an image defect rather than a galaxy.",
    "disk-edge-on::yes": "The galaxy is a flat disk seen exactly edge-on, a thin straight streak of light.",
    "disk-edge-on::no": "The galaxy is not a thin edge-on streak; it is seen face-on or tilted.",
    "has-spiral-arms::yes": "The galaxy shows spiral arms curving out from its centre.",
    "has-spiral-arms::no": "The galaxy shows no spiral arms at all.",
    "bar::yes": "A straight bar of light runs across the centre of the galaxy.",
    "bar::no": "There is no straight bar of light across the centre of the galaxy.",
    "merging::none": "The galaxy is alone and undisturbed, with no sign of merging.",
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


def volunteer_instructions(q, a):
    answers = ", ".join(api.QUESTIONS[q])
    hint = AHINT.get(key(q, a))
    label = f"'{a}'" + (f" ({hint})" if hint else "")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "
            f"They were asked: {QTEXT.get(q, q)} The possible answers were: {answers}. "
            f"Looking at this particular galaxy, would a typical volunteer choose the answer {label}? "
            "Reply with yes or no and nothing else.")


def statement_of(q, a):
    s = STATEMENT.get(key(q, a))
    if s:
        return s
    words = a.replace("-", " ")
    return f"Asked '{QTEXT.get(q, q)}', the right answer for this galaxy is '{words}'."


def visual_instructions(q, a):
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Look carefully at the image. "
            f"Statement: {statement_of(q, a)} Is this statement true for the galaxy in the image? "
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
        prompt = api.stored_prompt()
        if prompt is None:
            prompt = api.SEED_INSTRUCTIONS
        self.full = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))
        self.questions = chosen_questions()
        self.volunteer = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(volunteer_instructions(q, a)))
                          for q in self.questions for a in api.QUESTIONS[q]}
        self.visual = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(visual_instructions(q, a)))
                       for q in self.questions for a in api.QUESTIONS[q]}

    def forward(self, image):
        whole = api.normalise(api.parse(api.ask(self.full, image)))
        vol, vis = {}, {}
        for q in self.questions:
            answers = api.QUESTIONS[q]
            vol[q] = [expected(api.ask_probabilities(self.volunteer[key(q, a)], image, OPTIONS, max_tokens=2), YES_NO)
                      for a in answers]
            vis[q] = [expected(api.ask_probabilities(self.visual[key(q, a)], image, OPTIONS, max_tokens=2), YES_NO)
                      for a in answers]
        both = [whole, api.normalise(api.values(vol)), api.normalise(api.values(vis))]
        return api.result(api.clip(api.normalise(api.mean(both))))
