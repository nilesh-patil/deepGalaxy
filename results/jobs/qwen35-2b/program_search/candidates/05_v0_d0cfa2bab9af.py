"""One short call per question: the answers are listed as lettered options and the model replies with one letter.
Each answer's value is the model's probability for its letter, the expected value over the answer tokens. Each
question's values are then divided by their sum and clipped. The tree is walked level by level, and the calls of a
level run in parallel. A follow-up is asked only where its parent answer's probability is not negligible, which
keeps the number of calls per galaxy low. There is no optimisation step."""

import concurrent.futures

import dspy

from search import program_api as api

IDEA = "Answer-letter probabilities (expected value over answer tokens), one 1-token call per question, tree walked level by level with negligible branches skipped; no optimisation."

LETTERS = "ABCDEFGHIJ"
FOLLOW_AT = 0.1

HINTS = {
    "smooth-or-featured": "Smooth means a featureless rounded or elliptical glow; featured-or-disk means any visible disk, spiral arms, bar or other structure; artifact means a star, a satellite trail or a bad image.",
    "disk-edge-on": "Yes if the disk is seen exactly side-on as a thin streak or needle.",
    "has-spiral-arms": "Yes if any spiral arm pattern is visible, even a faint one.",
    "bar": "Yes if a straight elongated bar crosses the centre of the galaxy.",
    "bulge-size": "How large and bright the central bulge is compared with the disk.",
    "something-odd": "Yes for rings, lenses, tidal tails, mergers, dust lanes or irregular shapes.",
    "how-rounded": "Completely round, in between, or elongated like a cigar.",
    "bulge-shape": "The shape of the central bulge of a disk seen edge-on.",
    "spiral-winding": "How tightly the spiral arms wrap around the centre.",
    "spiral-arm-count": "How many distinct spiral arms are visible.",
}


def instruction(question):
    lines = [LETTERS[i] + ") " + a for i, a in enumerate(api.QUESTIONS[question])]
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked the "
            f"question '{question}'. {HINTS.get(question, '')}\nThe possible answers were:\n" + "\n".join(lines) +
            "\nMany volunteers looked at this image and they often disagreed. Which answer did most of them choose? "
            "Reply with the single letter of that answer and nothing else.")


def flat(probs):
    if isinstance(probs, dict):
        for name in ("probabilities", "probs"):
            inner = probs.get(name)
            if isinstance(inner, dict):
                return inner
        return probs
    return {}


def lookup(probs, token):
    for key in (token, " " + token):
        p = probs.get(key)
        if isinstance(p, (int, float)):
            return float(p)
    return api.NO_VALUE


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        options = list(LETTERS[:len(api.QUESTIONS[question])])
        probs = flat(api.ask_probabilities(self.ask[question], image, options, max_tokens=2))
        return [lookup(probs, t) for t in options]

    def forward(self, image):
        found, asked, level = {}, set(), [api.FIRST_QUESTION]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            while level:
                asked.update(level)
                got = list(ex.map(lambda q: self.read(q, image), level))
                nxt = []
                for q, vals in zip(level, got):
                    found[q] = vals
                    for a, v in zip(api.QUESTIONS[q], vals):
                        if v is None or v >= FOLLOW_AT:
                            for f in api.FOLLOW_UP.get((q, a), ()):
                                if f not in asked and f not in nxt:
                                    nxt.append(f)
                level = nxt
        return api.result(api.clip(api.normalise(api.values(found))))
