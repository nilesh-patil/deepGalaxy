"""One short call per question, asked only where the tree reaches it (at most five per galaxy). Each call asks
the model to reply with a single answer word, and the program reads the model's probabilities for the first
token of each answer word (api.ask_probabilities). It divides them by their sum within the question, so the
values are the model's own graded belief rather than a written percentage. A follow-up is asked when its
parent answer holds at least a fifth of the probability (or could not be read). Unread places stay empty.
No optimisation step."""

import dspy

from search import program_api as api

IDEA = "Per-question single-word replies read as normalised answer-token probabilities, walking the tree (max 5 short calls); no optimisation."

GATE = 0.2
MAX_CALLS = 5

ABOUT = {
    "smooth-or-featured": "Volunteers were asked whether the galaxy is simply smooth and rounded with no features "
                          "(smooth), shows any features such as a disk, arms, a bar or clumps (featured-or-disk), "
                          "or is not a galaxy at all but a star or image artifact (artifact).",
    "disk-edge-on": "Volunteers were asked whether the galaxy is a flat disk seen exactly edge-on, appearing as a "
                    "thin streak (yes), or not (no).",
    "has-spiral-arms": "Volunteers were asked whether there is any sign of spiral arms (yes or no).",
    "bar": "Volunteers were asked whether a straight bar of light runs through the centre of the galaxy (yes or no).",
    "bulge-size": "Volunteers were asked how prominent the bright central bulge is compared with the rest of the galaxy.",
    "how-rounded": "Volunteers were asked how rounded this smooth galaxy is: completely round, in between, or "
                   "elongated like a cigar.",
    "edge-on-bulge": "Volunteers were asked whether this edge-on disk has a bulge at its centre, and if so what shape it has.",
    "spiral-winding": "Volunteers were asked how tightly the spiral arms are wound around the centre.",
    "spiral-arm-count": "Volunteers were asked how many spiral arms the galaxy has.",
}


def instructions(question):
    answers = api.QUESTIONS[question]
    about = ABOUT.get(question, f"Galaxy Zoo volunteers were asked the question '{question}'.")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "
            + about + " Look carefully at the image and give the answer most volunteers would choose. "
            "Reply with exactly one of these words and nothing else: " + ", ".join(answers) + ".")


def read_probabilities(reply, options):
    table = reply if isinstance(reply, dict) else {}
    for key in ("probabilities", "probs"):
        if isinstance(table.get(key), dict):
            table = table[key]
    vals = []
    for option in options:
        v = table.get(option)
        vals.append(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None)
    if any(v is None for v in vals):
        return vals
    total = sum(vals)
    if total <= 0:
        return [None] * len(options)
    return [v / total for v in vals]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo and len(asked) < MAX_CALLS:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            options = list(api.QUESTIONS[q])
            vals = read_probabilities(api.ask_probabilities(self.ask[q], image, options), options)
            found[q] = vals
            for a, v in zip(options, vals):
                if v is None or v >= GATE:
                    todo += [f for f in api.FOLLOW_UP[(a and (q, a))] if f not in asked and f not in todo]
        return api.result(api.clip(api.values(found)))
