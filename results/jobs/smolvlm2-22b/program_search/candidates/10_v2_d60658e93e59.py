"""Four one-token calls per galaxy, each a lettered multiple choice.

smooth-or-featured is asked twice: once with smooth as A and featured-or-disk as B, once with the two swapped.
artifact stays C both times. disk-edge-on is asked twice: yes as A then B. Each call's letter probabilities are
mapped back to the answers they stood for, and each question's values are divided by their sum. The two calls of
a question are then averaged place by place (the plain mean of repeated calls). The other questions are left
without a value. There is no optimisation step.

Why: the earlier letter readouts collapsed to a constant because the model favours one letter position whatever
the image is. When each answer sits at each position once, that position preference averages out. Only the part
of the probabilities that moves with the image, and with what the options say, remains. At worst this lands near
an even split, the same as an unscored place, instead of a confident wrong constant.

Note on the failed short trial: the reported error ("failed to run command '~/.pixi/bin/pixi':
No such file or directory") came from the harness, which could not find its pixi executable. The trial never
reached this file. No line of this file caused that failure, so the program is unchanged. The run needs the pixi
installation restored (or the harness pointed at the right pixi path) and then a fresh trial."""

import dspy

from search import program_api as api

IDEA = ("Lettered multiple choice for smooth-or-featured and disk-edge-on, each asked twice with the answer order "
        "swapped; plain mean of the letter probabilities over the two orders (4 one-token calls); no optimisation.")

LETTERS = "ABCDEFGHIJ"

PLAN = (
    ("smooth-or-featured", ("smooth", "featured-or-disk", "artifact")),
    ("smooth-or-featured", ("featured-or-disk", "smooth", "artifact")),
    ("disk-edge-on", ("yes", "no")),
    ("disk-edge-on", ("no", "yes")),
)

WORDING = {
    "smooth-or-featured": "Is the galaxy simply smooth, does it show features or a disk, or is it not a galaxy "
                          "at all?",
    "disk-edge-on": "Could this be a disk viewed exactly edge-on?",
}

DESCRIBED = {
    ("smooth-or-featured", "smooth"): "smooth: a featureless, fuzzy round or oval glow fading out from a bright "
                                      "centre, with no disk, arms, bar or clumps",
    ("smooth-or-featured", "featured-or-disk"): "features or a disk: spiral arms, a bar, a flat disk, clumps, a "
                                                "ring or a dust lane",
    ("smooth-or-featured", "artifact"): "star or artifact: a star, a satellite trail or a broken image, not a "
                                        "galaxy",
    ("disk-edge-on", "yes"): "yes: a flat disk seen from the side, a thin streak, needle or narrow lens shape",
    ("disk-edge-on", "no"): "no: not edge-on; the galaxy's round or oval face can be seen",
}


def instructions(question, order):
    options = "\n".join(LETTERS[i] + ") " + DESCRIBED[(question, a)] for i, a in enumerate(order))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as Galaxy Zoo volunteers saw it. "
            "The volunteers were asked: " + WORDING[question] + "\nThe possible answers were:\n" + options + "\n"
            "Which answer would most volunteers choose for this galaxy? Reply with the letter of that answer only.")


def read(probs, letter):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    v = probs.get(letter)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return api.NO_VALUE


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.asks = [dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, order))) for q, order in PLAN]

    def forward(self, image):
        lists = []
        for (q, order), predictor in zip(PLAN, self.asks):
            letters = [LETTERS[i] for i in range(len(order))]
            probs = api.ask_probabilities(predictor, image, letters, max_tokens=1)
            by_answer = {a: read(probs, LETTERS[i]) for i, a in enumerate(order)}
            vals = [by_answer.get(a, api.NO_VALUE) for a in api.QUESTIONS[q]]
            lists.append(api.normalise(api.values({q: vals})))
        return api.result(api.clip(api.mean(lists)))
