"""Four one-token calls per galaxy, each a plain Yes/No question.

For smooth-or-featured there is one call per answer. The calls ask whether the galaxy is smooth, whether it shows
features or a disk, and whether it is a star or artifact. Each call's probability of "Yes" is read, and the
three are divided by their sum. For disk-edge-on, one call asks whether the galaxy is a disk seen edge-on. Its
probabilities of "Yes" and "No" are the two values, divided by their sum. The other questions are left without
a value. There is no optimisation step.

Why: the lettered readouts collapsed to a constant. The model put nearly all its probability on one letter
whatever the image was. A Yes/No question about one visible property is the form a small VLM handles best. If
the model says "Yes" too readily, it does so to all three answers, and dividing by their sum removes that. What
is left is how the image moves the model's confidence between the three descriptions."""

import dspy

from search import program_api as api

IDEA = ("One Yes/No call per answer of smooth-or-featured (P(Yes) of each, divided by their sum) and one Yes/No "
        "call for disk-edge-on (P(Yes), P(No) divided by their sum); four one-token calls; no optimisation.")

YES_NO = ["Yes", "No"]

PREAMBLE = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as Galaxy Zoo volunteers saw it: "
            "small and a little blurry, centred in the frame. ")

TAIL = "\nAnswer with one word: Yes or No."

ASKED = {
    "smooth": "Look at the object in the centre. Is it simply a smooth galaxy: a featureless, fuzzy round or oval "
              "glow that fades out evenly from a bright centre, with no disk, spiral arms, bar, clumps, ring or "
              "dust lane?",
    "featured": "Look at the object in the centre. Does this galaxy show any features or a disk: spiral arms, a "
                "bar, a flat disk (perhaps seen edge-on as a thin streak), clumps, a ring or a dark dust lane?",
    "artifact": "Look at the object in the centre. Is it not a galaxy at all: a bright star with spikes, a "
                "satellite or meteor trail, or a broken, striped or wrongly coloured image?",
    "edge": "Look at the galaxy in the centre. Is it a flat disk seen exactly edge-on: a thin streak, needle or "
            "narrow lens shape seen from the side?",
}


def make(name):
    return dspy.Predict(api.GalaxyVotes.with_instructions(PREAMBLE + ASKED[name] + TAIL))


def read(probs, token):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    v = probs.get(token)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return api.NO_VALUE


def yes(predictor, image):
    return read(api.ask_probabilities(predictor, image, YES_NO, max_tokens=1), "Yes")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.smooth = make("smooth")
        self.featured = make("featured")
        self.artifact = make("artifact")
        self.edge = make("edge")

    def forward(self, image):
        sf = [yes(self.smooth, image), yes(self.featured, image), yes(self.artifact, image)]
        probs = api.ask_probabilities(self.edge, image, YES_NO, max_tokens=1)
        edge = [read(probs, "Yes"), read(probs, "No")]
        vals = api.values({"smooth-or-featured": sf, "disk-edge-on": edge})
        return api.result(api.clip(api.normalise(vals)))
