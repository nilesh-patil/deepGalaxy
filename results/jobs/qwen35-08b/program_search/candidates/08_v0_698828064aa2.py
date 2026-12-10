"""One call per question for the top of the tree (smooth-or-featured, how-rounded, disk-edge-on,
has-spiral-arms; at most three per galaxy). Each call asks for the volunteers' percentages in the question's
one-line format, read with api.parse_question, normalised within the question and clipped. GEPA, with the
proposer as reflection model and api.metric's feedback, rewrites the instruction of each question's predictor
on the program pool. The zero-shot program is handed over first; GEPA's budget is capped in metric calls."""

import random

import dspy

from search import program_api as api

IDEA = "Per-question written percentages (top of the tree, max 3 calls) with each question's instruction rewritten by GEPA from metric feedback."

GATE = 0.15
MAX_CALLS = 3
ASKED = ("smooth-or-featured", "how-rounded", "disk-edge-on", "has-spiral-arms")

ABOUT = {
    "smooth-or-featured": "whether the galaxy is simply smooth and rounded with no features (smooth), shows any "
                          "features such as a disk, arms, a bar or clumps (featured-or-disk), or is a star or "
                          "image artifact rather than a galaxy (artifact)",
    "how-rounded": "how rounded this smooth galaxy is: completely round, in between, or cigar-shaped",
    "disk-edge-on": "whether the galaxy is a flat disk seen exactly edge-on, a thin streak of light (yes), or not (no)",
    "has-spiral-arms": "whether there is any sign of spiral arms (yes or no)",
}


def instructions(question):
    about = ABOUT.get(question, f"the question '{question}'")
    return ("This is a galaxy image from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked " + about
            + ". Volunteers often disagree, so look at this particular galaxy and estimate what percentage of "
            "volunteers chose each answer. Reply with exactly one line in this format, each N a whole number "
            "from 0 to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question])


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q)))
                    for q in ASKED if q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo and len(asked) < MAX_CALLS:
            q = todo.pop(0)
            if q in asked or q not in self.ask:
                continue
            asked.add(q)
            vals = api.parse_question(api.ask(self.ask[q], image), q)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v >= GATE:
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked and f not in todo]
        return api.result(api.clip(api.normalise(api.values(found))))


def optimise(program):
    api.handover(program)
    try:
        pool = api.pool()
        random.Random(0).shuffle(pool)
        n_hold = min(24, max(4, len(pool) // 3))
        heldout = pool[:n_hold]
        trainset = pool[n_hold:n_hold + 80]
        budget = 40 if api.time_left() < 600 else 260
        optimizer = dspy.GEPA(
            metric=api.metric,
            reflection_lm=api.proposer_lm(),
            max_metric_calls=budget,
            reflection_minibatch_size=4,
            num_threads=8,
            track_stats=False,
            seed=0,
        )
        best = optimizer.compile(program, trainset=trainset, valset=heldout)
        api.handover(best)
        return best
    except Exception:
        return program
