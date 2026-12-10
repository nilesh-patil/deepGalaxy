# Note: the short-trial failure ("failed to run command '~/.pixi/bin/pixi': No such file or
# directory") came from the harness environment (the pixi binary was missing), not from this file. Nothing in
# the program needed changing; it is returned as written so the trial can be rerun once pixi is available.
"""Four one-token calls per galaxy. Each asks about one answer: imagine five Galaxy Zoo volunteers looked at this
image; how many of them would give this answer? The reply is one digit from 0 to 5. The instruction says each
digit stands for a share: 0 is 0%, 1 is 20%, and so on up to 5, which is 100%. The value of the answer is the
expected value of that share over the model's probabilities of the six digit tokens, turned into a fraction.

The answers asked about are smooth and featured-or-disk (smooth-or-featured), and yes and no (disk-edge-on). The
two disk-edge-on values are divided by their sum. artifact and the other questions are left without a value.
There is no optimisation step.

Why: a choice question makes a small model put nearly all its probability on one option, so the readout comes
out 0 or 1. A count asks directly for a split. The expected value over the digits gives a graded number that can
sit anywhere between 0 and 1 and move with the image."""

import dspy

from search import program_api as api

IDEA = ("Per answer, 'how many of five volunteers would choose this' as one digit 0-5; the fraction is the "
        "expected value over the digit-token probabilities (4 one-token calls); no optimisation.")

LEVELS = 6
DIGITS = [str(d) for d in range(LEVELS)]
PERCENT = {str(d): 20 * d for d in range(LEVELS)}

WORDING = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk; does it show features "
                          "or a disk; or is it a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed exactly edge-on?",
}

DESCRIBED = {
    ("smooth-or-featured", "smooth"): "'smooth' (a featureless, fuzzy round or oval glow fading out from a bright "
                                      "centre, with no disk, spiral arms, bar or clumps)",
    ("smooth-or-featured", "featured-or-disk"): "'features or disk' (spiral arms, a bar, a flat disk, clumps, a "
                                                "ring or a dust lane can be seen)",
    ("disk-edge-on", "yes"): "'yes, edge-on' (a flat disk seen from the side: a thin streak, needle or narrow lens "
                             "shape)",
    ("disk-edge-on", "no"): "'no, not edge-on' (the galaxy's round or oval face can be seen)",
}

ASKED = (
    ("smooth-or-featured", "smooth"),
    ("smooth-or-featured", "featured-or-disk"),
    ("disk-edge-on", "yes"),
    ("disk-edge-on", "no"),
)


def instructions(question, answer):
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as Galaxy Zoo volunteers saw it: "
            "small and a little blurry. Imagine five volunteers looked at this image and were asked: "
            + WORDING[question] + "\nHow many of the five would answer " + DESCRIBED[(question, answer)] + "? "
            "Volunteers often disagree when a feature is faint, small or unclear. "
            "Reply with one digit from 0 to 5: 0 means none of them (0%), 1 means 20%, 2 means 40%, 3 means 60%, "
            "4 means 80%, 5 means all of them (100%).")


def read(probs, token):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    v = probs.get(token)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return api.NO_VALUE


def expected_fraction(probs):
    total = 0.0
    weighted = 0.0
    for d in DIGITS:
        p = read(probs, d)
        if p is None:
            continue
        total += p
        weighted += p * PERCENT[d]
    if total <= 0:
        return api.NO_VALUE
    return weighted / total / 100.0


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.asks = [dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a))) for q, a in ASKED]

    def forward(self, image):
        found = {q: [api.NO_VALUE] * len(api.QUESTIONS[q]) for q, _ in ASKED}
        for (q, a), predictor in zip(ASKED, self.asks):
            probs = api.ask_probabilities(predictor, image, DIGITS, max_tokens=1)
            found[q][list(api.QUESTIONS[q]).index(a)] = expected_fraction(probs)
        return api.result(api.clip(api.normalise(api.values(found))))
