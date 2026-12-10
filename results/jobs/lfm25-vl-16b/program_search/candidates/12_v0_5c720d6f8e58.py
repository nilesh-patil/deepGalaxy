"""Two stages per galaxy. First one greedy call asks the model to describe what it actually sees: smooth or
featured, roundness, edge-on disk, arms, bar, bulge, anything odd. Then one short multiple-choice call per
question, in two answer orders (as listed and reversed), shows the image together with that description. Each
call's answer-letter probabilities are mapped back to the answers and divided by their sum. The plain mean over
the two orders is taken, then each question's values are divided by their sum and clipped. A letter without a
probability stays without a value. There is no optimisation step."""

from concurrent.futures import ThreadPoolExecutor
import string

import dspy

from search import program_api as api

IDEA = "Describe-then-choose: one greedy description call, then per-question letter-probability calls (forward and reversed order, plain mean) conditioned on image plus description; no optimiser."

LETTERS = string.ascii_uppercase

DESCRIBE = (
    "This is an image of a galaxy from the Sloan Digital Sky Survey. In three or four short sentences, describe "
    "only what you actually see in this particular image: is it a smooth featureless blob or does it show a disk, "
    "structure or features; is it round or elongated; is a disk seen edge-on; are there spiral arms (how many, how "
    "tightly wound); is there a bar; how big is the central bulge; is there anything odd such as a ring, dust lane, "
    "merger or irregular shape; or is it a star or image artifact. Do not give any numbers."
)

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features "
                          "or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the galaxy (a ring, lens, dust lane, irregular shape, "
                     "merger or disturbance)?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "bulge-shape": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}

DESC = {
    "smooth-or-featured": {"smooth": "smooth and rounded, no sign of a disk or features",
                           "featured-or-disk": "shows features or a disk",
                           "artifact": "a star or an image artifact, not a galaxy"},
    "disk-edge-on": {"yes": "a disk seen exactly edge-on", "no": "not edge-on"},
    "has-spiral-arms": {"yes": "spiral arms are visible", "no": "no spiral arms"},
    "bar": {"yes": "a bar through the centre", "no": "no bar"},
    "bulge-size": {"no": "no bulge", "no-bulge": "no bulge", "just-noticeable": "a just noticeable bulge",
                   "obvious": "an obvious bulge", "dominant": "a dominant bulge"},
    "something-odd": {"yes": "something odd is present", "no": "nothing odd"},
    "how-rounded": {"round": "completely round", "completely-round": "completely round",
                    "in-between": "in between round and cigar-shaped", "cigar-shaped": "cigar-shaped, long and thin"},
    "bulge-shape": {"round": "a rounded bulge", "rounded": "a rounded bulge", "boxy": "a boxy bulge",
                    "no-bulge": "no bulge", "none": "no bulge"},
    "spiral-winding": {"tight": "tightly wound arms", "medium": "medium wound arms", "loose": "loosely wound arms"},
    "spiral-arm-count": {"1": "one arm", "2": "two arms", "3": "three arms", "4": "four arms",
                         "more-than-4": "more than four arms", "cant-tell": "the number of arms cannot be told"},
}


def describe(question, answer):
    return DESC.get(question, {}).get(answer, answer)


def context_of(question):
    parents = [(q, a) for (q, a), follow in api.FOLLOW_UP.items() if question in follow]
    if not parents:
        return "Every volunteer was asked this question."
    said = " or ".join(f"'{describe(q, a)}' to the question '{q}'" for q, a in parents)
    return f"This question was asked only of volunteers who had answered {said}."


def order_of(question, reverse):
    answers = list(api.QUESTIONS[question])
    return answers[::-1] if reverse else answers


def instruction(question, reverse, seen):
    order = order_of(question, reverse)
    lines = "\n".join(f"{LETTERS[i]}) {b} ({describe(question, b)})" for i, b in enumerate(order))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. An observer looking at this image "
            f"wrote:\n\"{seen}\"\n"
            f"Galaxy Zoo volunteers were asked: {HINTS.get(question, question)} {context_of(question)}\n"
            f"The possible answers were:\n{lines}\n"
            "Using the image and the observer's description, which answer did most of those volunteers choose? "
            "Reply with the single capital letter of that answer and nothing else.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.describe = dspy.Predict(api.GalaxyVotes.with_instructions(DESCRIBE))
        self.jobs = [(q, rev) for q in api.QUESTIONS for rev in (False, True)]

    def one(self, lm, job, image, seen):
        q, rev = job
        order = order_of(q, rev)
        letters = list(LETTERS[:len(order)])
        predictor = dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, rev, seen)))
        with dspy.context(lm=lm):
            probs = api.ask_probabilities(predictor, image, letters, max_tokens=2)
        if not isinstance(probs, dict):
            probs = {}
        by_answer = {b: probs.get(letter) for letter, b in zip(letters, order)}
        raw = [by_answer[b] for b in api.QUESTIONS[q]]
        return api.normalise(api.values({q: raw}))[api.question_slice(q)]

    def forward(self, image):
        lm = api.lm()
        with dspy.context(lm=lm):
            seen = api.ask(self.describe, image)
        seen = (seen if isinstance(seen, str) else "").strip().replace('"', "'")[:900] or "(no description)"
        with ThreadPoolExecutor(max_workers=8) as ex:
            got = list(ex.map(lambda job: self.one(lm, job, image, seen), self.jobs))
        per_q = {}
        for (q, rev), vals in zip(self.jobs, got):
            per_q.setdefault(q, []).append(list(vals))
        found = {q: api.mean(lists) for q, lists in per_q.items()}
        return api.result(api.clip(api.normalise(api.values(found))))
