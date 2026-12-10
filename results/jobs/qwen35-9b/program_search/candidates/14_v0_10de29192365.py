"""Each answer is put to the model as a plain yes/no question; the value is the probability of "Yes".

Letter menus gave biased, peaked values and digit counts collapsed. Here every answer becomes a direct question
("Would a typical volunteer answer 'bar: yes'?"), the reply is one word, and the answer's value is
P(Yes) / (P(Yes) + P(No)) over the first reply token. A yes/no question is one call about its first answer, and
the second answer is the rest of that split. A question with more answers gets one call per answer, and its
values are divided by their sum. Values are clipped. The tree is walked; a follow-up is asked where the parent
answer's share is at least 20%, with a cap of 12 calls per galaxy. There is no optimisation step.
"""

import dspy

from search import program_api as api

IDEA = "Per answer, a plain yes/no question; value = P(Yes)/(P(Yes)+P(No)) of the first token; normalised per question; tree walk, 12-call cap; zero-shot."

OPTIONS = ["Yes", "No"]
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

SIG = api.GalaxyVotes.append("candidate_answer", dspy.InputField(desc="the answer to judge"), type_=str)


def find_parents():
    found = {}
    for (q, a), follow in api.FOLLOW_UP.items():
        for f in follow:
            found.setdefault(f, []).append((q, a))
    return found


PARENTS = find_parents()


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    cond = ""
    if question in PARENTS:
        led = "; or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        cond = f"This question was only put to volunteers who had answered {led}; think only of them. "
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked "
            f"'{question}': {DESCRIBE.get(question, question)} The possible answers were: {answers}. " + cond +
            "Would a typical volunteer looking at this image choose the answer given under candidate_answer? "
            "Reply with one word, Yes or No.")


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

    def yes(self, question, answer, image):
        try:
            reply = api.ask_probabilities(self.ask[question], image, list(OPTIONS), max_tokens=2,
                                          candidate_answer=answer)
        except Exception:
            return None
        py, pn = probabilities(reply, OPTIONS)
        py, pn = py or 0.0, pn or 0.0
        if py + pn <= 0:
            return None
        return py / (py + pn)

    def read(self, question, image):
        answers = api.QUESTIONS[question]
        if len(answers) == 2:
            p = self.yes(question, answers[0], image)
            return [None, None] if p is None else [p, 1 - p]
        return [self.yes(question, a, image) for a in answers]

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
