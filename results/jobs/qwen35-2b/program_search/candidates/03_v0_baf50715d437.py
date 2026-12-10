"""One call per question, asked only where the question tree reaches it (following every answer the reply did
not rule out), written percentages read by the per-question parser, normalised and clipped. The optimisation step
runs GEPA with the proposer as reflection model on a pool subset, rewriting the per-question instructions."""

import random

import dspy

from search import program_api as api

IDEA = "Per-question calls walking the tree, written percentages; GEPA rewrites each question's instruction from the metric's feedback."

HINTS = {
    "smooth-or-featured": "Smooth means a featureless rounded or elliptical glow; featured-or-disk means any visible disk, arms, bar or structure; artifact means a star, satellite trail or bad image.",
    "disk-edge-on": "Yes if the disk is seen side-on as a thin streak or needle.",
    "has-spiral-arms": "Yes if any spiral arm pattern is visible, even faint.",
    "bar": "Yes if a straight elongated bar crosses the centre.",
    "bulge-size": "How bright and large the central bulge is relative to the disk.",
    "something-odd": "Yes for rings, lenses, tidal tails, mergers, dust lanes or irregular shapes.",
    "how-rounded": "Completely round, in between, or cigar-shaped elongated.",
    "bulge-shape": "The shape of the central bulge of an edge-on disk.",
    "spiral-winding": "How tightly the arms wrap around the centre.",
    "spiral-arm-count": "How many distinct spiral arms are visible.",
}


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{question}' with the answers {answers}. {HINTS.get(question, '')} Volunteers often disagree, so "
            "spread the percentages to reflect how uncertain the image is rather than giving 100 to one answer. "
            "Estimate what percentage of volunteers chose each answer. Answer with exactly one line in this format, "
            "each N a whole number from 0 to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question])


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = api.parse_question(api.ask(self.ask[q], image), q)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n = len(pool)
    short = api.time_left() < 600 or n < 100
    if short:
        n_val = max(4, n // 3)
        trainset, valset = pool[n_val:], pool[:n_val]
        calls = 3 * n_val + 12
    else:
        valset, trainset = pool[:24], pool[24:224]
        calls = 260
    try:
        gepa = dspy.GEPA(metric=api.metric, reflection_lm=api.proposer_lm(), max_metric_calls=calls,
                         reflection_minibatch_size=3, num_threads=8, track_stats=False, seed=0)
        best = gepa.compile(program, trainset=trainset, valset=valset)
    except Exception:
        return program
    api.handover(best)
    return best
