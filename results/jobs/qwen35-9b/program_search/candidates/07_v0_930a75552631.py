"""One short call per question with one labelled pool galaxy per question as an example.

The program walks the question tree with one request per question and a one-line written reply, as in a plain
per-question program. Before the galaxy, each question's predictor holds one example: a pool galaxy's image,
then its true vote split for that question written as whole percentages in the one-line format. Examples come
only from pool galaxies with at least 10 votes on the question. The examples show the model the real scale of
volunteer disagreement.

The optimisation step hands over the program without examples first. Each try draws one example galaxy per
question and places it in that question's predictor through dspy.LabeledFewShot. The try is scored with
dspy.Evaluate and api.metric on held-out pool galaxies. A try is kept only if it scores best so far and its
measured latency, scaled to 300 galaxies, stays well inside the scoring limit. The best is handed over after
each improvement.
"""

import random
import time

import dspy

from search import program_api as api

IDEA = "Tree-walked one-line calls per question, each with one labelled pool galaxy (true split) as example; LabeledFewShot random search with a latency guard."

OUT = next(iter(api.GalaxyVotes.output_fields))
FOLLOW_SHARE = 0.1
MIN_VOTES = 10
SCORING_CAP = 900.0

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
            "on small, faint or blurry galaxies, so split the votes realistically.\n"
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


class Holder(dspy.Module):
    """One predictor in a module of its own, so LabeledFewShot fills that predictor alone."""

    def __init__(self, predictor=None):
        super().__init__()
        self.predict = predictor if predictor is not None else dspy.Predict(api.GalaxyVotes)

    def forward(self, image):
        return self.predict(image=image)


def usable(ex, question):
    fr = ex.fractions[api.question_slice(question)]
    if any(v is None for v in fr):
        return False
    votes = getattr(ex, "votes", None) or {}
    return (votes.get(question) or 0) >= MIN_VOTES


def line(ex, question):
    fr = ex.fractions[api.question_slice(question)]
    return f"{question}: " + " ".join(f"{a}={round(100 * v)}" for a, v in zip(api.QUESTIONS[question], fr))


def demo(ex, question):
    return dspy.Example(image=ex.image, galaxy_id=ex.galaxy_id, **{OUT: line(ex, question)}).with_inputs("image")


def place(program, question, ex):
    held = dspy.LabeledFewShot(k=1).compile(Holder(program.ask[question]), trainset=[demo(ex, question)])
    program.ask[question] = held.predict


def score_of(res):
    s = getattr(res, "score", res)
    try:
        return float(s)
    except Exception:
        return float("-inf")


def optimise(program):
    api.handover(program)
    pool = api.pool()
    rng = random.Random(0)
    rng.shuffle(pool)
    n_dev = min(32, max(4, len(pool) // 2))
    devset = [ex.with_inputs("image") for ex in pool[:n_dev]]
    rest = pool[n_dev:]
    by_q = {q: [ex for ex in rest if usable(ex, q)] for q in api.QUESTIONS}

    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    start = time.time()
    best, best_score = program, score_of(evaluate(program))
    last = time.time() - start
    tries = 0
    while tries < 12 and api.time_left() > 2.5 * last + 30:
        tries += 1
        try:
            cand = Program()
            for q in api.QUESTIONS:
                if by_q[q]:
                    place(cand, q, rng.choice(by_q[q]))
            start = time.time()
            s = score_of(evaluate(cand))
            took = time.time() - start
        except Exception:
            continue
        last = max(last, took)
        if took * 300 / len(devset) > SCORING_CAP:
            continue
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
