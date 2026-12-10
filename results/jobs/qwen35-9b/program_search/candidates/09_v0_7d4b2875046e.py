"""Per answer, one call asking how many of 9 volunteers chose that answer, read from the digit-token
probabilities.

Letter readouts gave peaked values (0.40) and letter menus gave biased ones (0.33). Here every answer of a
question with three or more answers gets its own short request: the image, then an instruction saying what
the question means and which earlier answer led to it. A field then asks for one digit: how many of 9
randomly chosen volunteers picked that answer. The answer's value is the expected digit over the
probabilities of the tokens "0".."9", taken over the digits that have a probability, divided by 9.

A yes/no question is one request about its first answer. Each digit d states the split d/9 and (9-d)/9, and
both values are the expected split over the digit probabilities. Each question's values are divided by their
sum and clipped. The tree is walked: a follow-up is asked where the parent answer's share is at least 20%.
A per-galaxy cap of 12 short calls keeps scoring inside the clock, and a question the cap leaves out stays
without a value. Replies are one token long. There is no optimisation step.
"""

import dspy

from search import program_api as api

IDEA = "Per answer, one call 'how many of 9 volunteers chose X'; value = expected digit over 0-9 token probabilities /9, normalised per question; yes/no in one call; tree walk, 12-call cap; zero-shot."

DIGITS = [str(d) for d in range(10)]
OF = 9
FOLLOW_SHARE = 0.2
MAX_CALLS = 12

DESCRIBE = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy (completely round, in between, or cigar-shaped)?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "merging": "Is the galaxy merging with another galaxy or disturbed (tidal tails, debris)?",
}


def find_parents():
    found = {}
    for (q, a), follow in api.FOLLOW_UP.items():
        for f in follow:
            found.setdefault(f, []).append((q, a))
    return found


PARENTS = find_parents()

SIG = api.GalaxyVotes.append("reply_with", dspy.InputField(desc="the form of the reply"), type_=str)


def condition(question):
    if question not in PARENTS:
        return ""
    led = "; or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
    return (f"This question was only put to volunteers who had answered {led}. "
            "Think only of those volunteers.\n")


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Many Galaxy Zoo volunteers looked at "
            f"it and answered the question '{question}': {DESCRIBE.get(question, question)} "
            f"The possible answers were: {answers}.\n"
            + condition(question) +
            "Volunteers often disagree, most of all on small, faint or blurry galaxies, so most answers get at "
            "least a few votes. Picture 9 of those volunteers chosen at random. "
            "Reply in the form given under reply_with.")


def reply_form(question, answer):
    answers = api.QUESTIONS[question]
    if len(answers) == 2:
        return (f"one digit from 0 to 9 and nothing else: how many of the 9 volunteers answered '{answers[0]}' "
                f"(the others answered '{answers[1]}')")
    return f"one digit from 0 to 9 and nothing else: how many of the 9 volunteers answered '{answer}'"


def probabilities(reply, options):
    probs = reply
    if isinstance(reply, dict) and isinstance(reply.get("probabilities"), dict):
        probs = reply["probabilities"]
    if not isinstance(probs, dict):
        return [None] * len(options)
    out = []
    for o in options:
        p = probs.get(o)
        out.append(float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else None)
    return out


def follow_ups(question, vals):
    total = sum(v for v in vals if v is not None)
    out = []
    for a, v in zip(api.QUESTIONS[question], vals):
        if v is None or total <= 0 or v >= FOLLOW_SHARE * total:
            out += list(api.FOLLOW_UP.get((question, a), ()))
    return out


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(SIG.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def count(self, question, answer, image):
        """Expected number of the 9 volunteers, over the digit-token probabilities; None if none was read."""
        try:
            reply = api.ask_probabilities(self.ask[question], image, list(DIGITS), max_tokens=1,
                                          reply_with=reply_form(question, answer))
        except Exception:
            return None
        seen = [(p, d) for d, p in enumerate(probabilities(reply, DIGITS)) if p is not None and p > 0]
        total = sum(p for p, _ in seen)
        if total <= 0:
            return None
        return sum(p * d for p, d in seen) / total

    def read(self, question, image):
        answers = api.QUESTIONS[question]
        if len(answers) == 2:
            c = self.count(question, answers[0], image)
            # each digit d states the split d/9 and (9-d)/9; the expected split over the digit probabilities
            return [None, None] if c is None else [c / OF, (OF - c) / OF]
        out = []
        for a in answers:
            c = self.count(question, a, image)
            out.append(None if c is None else c / OF)
        return out

    def forward(self, image):
        found, todo, asked, calls = {}, [api.FIRST_QUESTION], set(), 0
        while todo:
            q = todo.pop(0)
            if q in asked or q not in self.ask:
                continue
            asked.add(q)
            k = len(api.QUESTIONS[q])
            need = 1 if k == 2 else k
            if calls + need > MAX_CALLS:
                continue
            calls += need
            vals = self.read(q, image)
            found[q] = vals
            todo += [f for f in follow_ups(q, vals) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))
