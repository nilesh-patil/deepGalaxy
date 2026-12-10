"""One call per question, read from the model's probabilities instead of written percentages.

Each of the ten questions is put to the model as a lettered multiple choice. The question says which earlier
answer led to it, so the condition is stated. The model is asked which answer one randomly chosen volunteer
picked. The probabilities of the answer letters, as the first token of the reply, are the predicted vote
fractions. They are divided by their sum per question and clipped. The replies are only a few tokens long, so
ten calls per galaxy stay cheap. There is no optimisation step.
"""

import dspy

from search import program_api as api

IDEA = "Per-question lettered multiple choice; vote fractions = answer-letter token probabilities (normalised per question), no optimisation."

LETTERS = "ABCDEFGHIJ"

DESCRIBE = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features or a disk, or is it a star / image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy (completely round, in between, or cigar-shaped)?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "merging": "Is the galaxy merging with another or disturbed (tidal debris)?",
}


def _parents():
    found = {}
    for (q, a), follow in api.FOLLOW_UP.items():
        for f in follow:
            found.setdefault(f, []).append((q, a))
    return found


PARENTS = _parents()


def instructions(question):
    answers = api.QUESTIONS[question]
    choices = "\n".join(f"{LETTERS[i]}) {a}" for i, a in enumerate(answers))
    cond = ""
    if question in PARENTS:
        led = "; or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        cond = f"This question was only asked of volunteers who had answered {led}.\n"
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Many Galaxy Zoo volunteers looked at "
            f"it and answered the question '{question}': {DESCRIBE.get(question, question)}\n"
            + cond +
            "Think of one volunteer picked at random from those who answered. Which answer did that volunteer "
            "choose? Volunteers often disagree, especially on faint or small galaxies.\n"
            f"{choices}\n"
            "Reply with the letter only.")


def _numbers(reply, options):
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


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q in api.QUESTIONS:
            options = list(LETTERS[:len(api.QUESTIONS[q])])
            try:
                reply = api.ask_probabilities(self.ask[q], image, options, max_tokens=4)
            except Exception:
                reply = None
            found[q] = _numbers(reply, options)
        return api.result(api.clip(api.normalise(api.values(found))))
