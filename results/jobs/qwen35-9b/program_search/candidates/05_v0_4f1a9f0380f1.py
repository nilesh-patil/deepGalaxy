"""One short call per question, walking the question tree, read as written percentages; GEPA rewrites the
ten per-question instructions.

The single ten-line call of the earlier stage is slow, and it barely beats its own constant-answer score.
This program asks each question in its own request. Each request is the image, then an instruction that says
what the question means, which earlier answer led to it, and that volunteers usually disagree. The reply is
one line ("smooth=N featured-or-disk=N artifact=N"), read by api.parse_question. A follow-up question is asked
only where the parent answer got at least a tenth of the parent's written votes (or could not be read).
Elsewhere it stays without a value, and the scorer puts 1/k there.
The values of each question are divided by their sum and clipped.

The optimisation step hands over the program as written first. It then times one evaluation on pool
galaxies and sizes a dspy.GEPA metric-call budget from that latency, so GEPA can end inside the clock. GEPA
rewrites the per-question instructions from api.metric feedback, with api.proposer_lm() reflecting, and its
result is handed over.
"""

import random
import time

import dspy

from search import program_api as api

IDEA = "One one-line call per question walking the tree (follow-ups where the parent got >=10%), written percentages; GEPA rewrites the ten instructions with a latency-sized budget."

FOLLOW_SHARE = 0.1

DESCRIBE = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy (completely round, in between, or cigar-shaped)?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "merging": "Is the galaxy merging with another galaxy or disturbed (tidal tails, debris)?",
}


def find_parents():
    found = {}
    for (q, a), follow in api.FOLLOW_UP.items():
        for f in follow:
            found.setdefault(f, []).append((q, a))
    return found


PARENTS = find_parents()


def condition(question):
    if question not in PARENTS:
        return ""
    led = "; or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
    return (f"This question was only put to volunteers who had answered {led}. "
            "Give the split among those volunteers only.\n")


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Many Galaxy Zoo volunteers looked at "
            f"it and answered the question '{question}': {DESCRIBE.get(question, question)} "
            f"The possible answers were: {answers}.\n"
            + condition(question) +
            "Estimate what percentage of those volunteers chose each answer. Volunteers often disagree, especially "
            "on small, faint or blurry galaxies, so split the votes realistically; give one answer nearly all the "
            "votes only when the image leaves no doubt.\n"
            "Do not explain. Reply with exactly one line in this format, each N a whole number from 0 to 100, the "
            "numbers adding up to 100, and nothing else:\n" + api.FORMAT_LINES[question])


def follow_ups(question, vals):
    total = sum(v for v in vals if v is not None)
    out = []
    for a, v in zip(api.QUESTIONS[question], vals):
        if v is None or total <= 0 or v >= FOLLOW_SHARE * total:
            out += list(api.FOLLOW_UP.get((question, a), ()))
    return out


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked or q not in self.ask:
                continue
            asked.add(q)
            try:
                text = api.ask(self.ask[q], image)
            except Exception:
                text = ""
            vals = api.parse_question(text or "", q)
            found[q] = vals
            todo += [f for f in follow_ups(q, vals) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(16, max(4, len(pool) // 3))
    devset = pool[:n_dev]
    fitset = pool[n_dev:n_dev + 200]
    if not fitset:
        return program

    latency = 30.0
    try:
        evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                                 display_progress=False, max_errors=10 * len(devset))
        start = time.time()
        evaluate(program)
        latency = max(1.0, time.time() - start)
    except Exception:
        pass

    minibatch = 4
    per_iteration = 3 * latency + 40
    iterations = int(0.7 * api.time_left() / per_iteration)
    if iterations < 2:
        return program
    budget = n_dev + iterations * (2 * minibatch + n_dev // 2)
    try:
        gepa = dspy.GEPA(
            metric=api.metric,
            max_metric_calls=budget,
            reflection_lm=api.proposer_lm(),
            reflection_minibatch_size=minibatch,
            candidate_selection_strategy="pareto",
            num_threads=16,
            track_stats=False,
        )
        best = gepa.compile(program, trainset=fitset, valset=devset)
    except Exception:
        return program
    api.handover(best)
    return best
