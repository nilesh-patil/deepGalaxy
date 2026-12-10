"""One short call per question, asked twice: once with the answers numbered in their listed order and once in
reversed order. The model replies with one number. Each answer's value in a call is the model's probability for
its number token, out of the answer tokens. The two calls' values are averaged place by place (the plain mean of
repeated calls), which cancels a preference for the first or last label. Each question's values are then divided
by their sum and clipped. The request asks which answer a randomly picked volunteer gave rather than which most
chose. The tree is walked level by level with calls in parallel, following a branch only where its parent answer
is the largest or holds at least 30 percent. No optimisation step."""

import concurrent.futures

import dspy

from search import program_api as api

IDEA = "Per-question answer-token probabilities averaged over forward and reversed option order (debiased, softer), random-volunteer framing, tree walked with plausible branches only; no optimisation."

FOLLOW_AT = 0.3
ORDERS = ("fwd", "rev")

HINTS = {
    "smooth-or-featured": "Smooth means a featureless, rounded or elliptical glow; featured-or-disk means any visible disk, spiral arms, bar or other structure; artifact means a star, a satellite trail or a bad image.",
    "disk-edge-on": "Yes if the disk is seen side-on, as a thin streak or needle.",
    "has-spiral-arms": "Yes if any spiral arm pattern is visible, even a faint one.",
    "bar": "Yes if a straight elongated bar crosses the centre of the galaxy.",
    "bulge-size": "How large and bright the central bulge is compared with the disk.",
    "something-odd": "Yes for rings, lenses, tidal tails, mergers, dust lanes or irregular shapes.",
    "how-rounded": "Completely round, in between, or elongated like a cigar.",
    "bulge-shape": "The shape of the central bulge of a disk seen edge-on.",
    "spiral-winding": "How tightly the spiral arms wrap around the centre.",
    "spiral-arm-count": "How many distinct spiral arms are visible.",
}


def ordered(question, order):
    answers = list(api.QUESTIONS[question])
    return answers if order == "fwd" else answers[::-1]


def instruction(question, order):
    lines = [str(i + 1) + ") " + a for i, a in enumerate(ordered(question, order))]
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked the "
            f"question '{question}'. {HINTS.get(question, '')}\nThe possible answers were:\n" + "\n".join(lines) +
            "\nMany volunteers looked at this image and they often disagreed. Imagine one of those volunteers "
            "picked at random. Which answer did that volunteer give? Reply with the number of the answer only.")


def flat(probs):
    if isinstance(probs, dict):
        for name in ("probabilities", "probs"):
            inner = probs.get(name)
            if isinstance(inner, dict):
                return inner
        return probs
    return {}


def prob_of(probs, token):
    total, seen = 0.0, False
    for key, p in probs.items():
        if isinstance(key, str) and isinstance(p, (int, float)) and not isinstance(p, bool):
            if key.strip().lower() == token.lower():
                total += float(p)
                seen = True
    return total if seen else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {}
        for q in api.QUESTIONS:
            for o in ORDERS:
                self.ask[q + "__" + o] = dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, o)))

    def read(self, question, order, image):
        answers = ordered(question, order)
        labels = [str(i + 1) for i in range(len(answers))]
        probs = flat(api.ask_probabilities(self.ask[question + "__" + order], image, labels, max_tokens=2))
        ps = [prob_of(probs, t) for t in labels]
        total = sum(p for p in ps if p is not None)
        by_answer = {}
        for a, p in zip(answers, ps):
            by_answer[a] = api.NO_VALUE if (p is None or total <= 0) else p / total
        return [by_answer[a] for a in api.QUESTIONS[question]]

    def forward(self, image):
        found, asked, level = {}, set(), [api.FIRST_QUESTION]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            while level:
                asked.update(level)
                jobs = [(q, o) for q in level for o in ORDERS]
                got = list(ex.map(lambda j: self.read(j[0], j[1], image), jobs))
                by_job = dict(zip(jobs, got))
                nxt = []
                for q in level:
                    vals = api.mean([by_job[(q, o)] for o in ORDERS])
                    found[q] = vals
                    present = [v for v in vals if v is not None]
                    s = sum(present)
                    top = max(present) if present else None
                    for a, v in zip(api.QUESTIONS[q], vals):
                        go = v is None or s <= 0 or v / s >= FOLLOW_AT or v == top
                        if go:
                            for f in api.FOLLOW_UP.get((q, a), ()):
                                if f not in asked and f not in nxt:
                                    nxt.append(f)
                level = nxt
        return api.result(api.clip(api.normalise(api.values(found))))
