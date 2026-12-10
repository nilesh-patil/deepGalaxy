"""One call per question; the answer tokens stand for whole vote splits, read as an expected value.

Reading plain answer-letter probabilities (one letter per answer) gave peaked, overconfident fractions.
Here each lettered option is a complete split of the votes, for example "B) yes 90%, no 10%". The splits are
all compositions of the question's answers on the finest grid that fits in at most 20 letters:
* 10% steps for yes/no questions;
* 25% steps for three answers;
* thirds for four answers;
* a plain choice for six answers.
The model is asked which split is closest to how the volunteers voted. The reply is one letter.

Each answer's value is the expected value, over the probabilities of the option letters, of the percentage
that option states for it, turned into a fraction. Only letters with a reported probability enter. The
question's values are then divided by their sum and clipped. A follow-up is asked only where the parent
answer's expected share is at least 5%. Otherwise it stays without a value. There is no optimisation step.
"""

import math
import string

import dspy

from search import program_api as api

IDEA = "Per question, lettered menu of whole vote splits; values = expected split over letter-token probabilities (normalised), tree walk, zero-shot."

LETTERS = string.ascii_uppercase
MAX_OPTIONS = min(20, api.MAX_TOP_LOGPROBS)
FOLLOW_SHARE = 0.05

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


def compositions(total, k):
    if k == 1:
        return [(total,)]
    out = []
    for first in range(total, -1, -1):
        for rest in compositions(total - first, k - 1):
            out.append((first,) + rest)
    return out


def splits(k):
    units = 1
    for u in range(1, 11):
        if math.comb(u + k - 1, k - 1) <= MAX_OPTIONS:
            units = u
    return [tuple(round(100 * n / units) for n in c) for c in compositions(units, k)]


SPLITS = {q: splits(len(a)) for q, a in api.QUESTIONS.items()}


def condition(question):
    if question not in PARENTS:
        return ""
    led = "; or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
    return (f"This question was only put to volunteers who had answered {led}. "
            "Think only of those volunteers.\n")


def menu(question):
    answers = api.QUESTIONS[question]
    lines = []
    for i, s in enumerate(SPLITS[question]):
        parts = [f"{a} {p}%" for a, p in zip(answers, s) if p > 0]
        lines.append(f"{LETTERS[i]}) " + ", ".join(parts))
    return "\n".join(lines)


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Many Galaxy Zoo volunteers looked at "
            f"it and answered the question '{question}': {DESCRIBE.get(question, question)} "
            f"The possible answers were: {answers}.\n"
            + condition(question) +
            "Volunteers often disagree, especially on small, faint or blurry galaxies, so the votes are usually "
            "split between answers. Which of these splits is closest to how the volunteers' votes were divided? "
            "(Answers not listed in an option got no votes in it.)\n"
            + menu(question) +
            "\nReply with the letter only.")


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
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        k = len(api.QUESTIONS[question])
        opts = SPLITS[question]
        letters = list(LETTERS[:len(opts)])
        try:
            reply = api.ask_probabilities(self.ask[question], image, letters, max_tokens=4)
        except Exception:
            return [None] * k
        seen = [(p, s) for p, s in zip(probabilities(reply, letters), opts) if p is not None]
        if not seen:
            return [None] * k
        # expected value of each answer's stated percentage over the option-letter probabilities, as a fraction
        return [sum(p * s[j] / 100 for p, s in seen) for j in range(k)]

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked or q not in self.ask:
                continue
            asked.add(q)
            vals = self.read(q, image)
            found[q] = vals
            todo += [f for f in follow_ups(q, vals) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))
