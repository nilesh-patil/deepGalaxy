"""One short Yes/No call per answer (one call for a yes/no question). Each call shows the image, names the Galaxy
Zoo question, says which volunteers were asked it, and asks whether a volunteer would pick that one answer for
this galaxy. The value is the expected answer over the probabilities of the two answer tokens, with Yes as 1
and No as 0. For a yes/no question, the two token probabilities give the two answers' values. Each question's
values are divided by their sum and clipped. Where neither token has a probability, the value stays without one.
There is no optimisation step."""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Per-answer Yes/No calls (one call for yes/no questions); value = P(Yes) over the Yes/No answer tokens, normalised per question; no optimiser."

TOKENS = ["Yes", "No"]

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


def is_binary(question):
    return set(api.QUESTIONS[question]) == {"yes", "no"}


def instruction(question, answer):
    if is_binary(question):
        return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
                f"{HINTS.get(question, question)} {context_of(question)}\n"
                "Look closely at this particular image. Would a volunteer answer yes for this galaxy? "
                "Reply with Yes or No and nothing else.")
    options = "; ".join(describe(question, b) for b in api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{HINTS.get(question, question)} The possible answers were: {options}. {context_of(question)}\n"
            f"Look closely at this particular image. Would a volunteer pick the answer '{describe(question, answer)}' "
            "for this galaxy? Reply with Yes or No and nothing else.")


def key_of(question, answer):
    return f"{question}/{answer}"


def jobs_of():
    jobs = []
    for q, answers in api.QUESTIONS.items():
        if is_binary(q):
            jobs.append((q, "yes"))
        else:
            jobs += [(q, a) for a in answers]
    return jobs


def number(p):
    return p if isinstance(p, (int, float)) and p > 0 else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.jobs = jobs_of()
        self.ask = {key_of(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a)))
                    for q, a in self.jobs}

    def one(self, lm, job, image):
        q, a = job
        with dspy.context(lm=lm):
            probs = api.ask_probabilities(self.ask[key_of(q, a)], image, TOKENS, max_tokens=2)
        if not isinstance(probs, dict):
            probs = {}
        return number(probs.get("Yes")), number(probs.get("No"))

    def forward(self, image):
        lm = api.lm()
        with ThreadPoolExecutor(max_workers=8) as ex:
            got = list(ex.map(lambda job: self.one(lm, job, image), self.jobs))
        found = {}
        for (q, a), (py, pn) in zip(self.jobs, got):
            if is_binary(q):
                pair = {"yes": py, "no": pn}
                found[q] = [pair[b] for b in api.QUESTIONS[q]]
                continue
            total = (py or 0.0) + (pn or 0.0)
            value = (py or 0.0) / total if total > 0 else api.NO_VALUE
            found.setdefault(q, [api.NO_VALUE] * len(api.QUESTIONS[q]))
            found[q][list(api.QUESTIONS[q]).index(a)] = value
        return api.result(api.clip(api.normalise(api.values(found))))
