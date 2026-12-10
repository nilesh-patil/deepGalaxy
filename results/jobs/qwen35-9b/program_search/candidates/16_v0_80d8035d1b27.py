"""The single ten-line call with an answer-only instruction and one labelled pool galaxy before the question.

Two labelled examples with the long-reply stored prompt ran past the scoring clock. Here the instruction asks
for the ten lines at once with no reasoning, so replies are short, and only one example galaxy is placed: its
image, then its true vote fractions in the pool's ten-line form. The example shows the model the real scale of
volunteer disagreement and which questions go unasked. The optimisation step hands over the program without
an example, then draws example galaxies, places each with dspy.LabeledFewShot, and scores it with
dspy.Evaluate and api.metric on held-out pool galaxies. A try is handed over only if it beats the best so far
and its latency, scaled to 300 galaxies, stays well inside the scoring limit.
"""

import random
import time

import dspy

from search import program_api as api

IDEA = "Answer-only single ten-line call + 1 labelled pool galaxy (true fractions) as example; LabeledFewShot random search with latency guard."

OUT = next(iter(api.GalaxyVotes.output_fields))
SCORING_CAP = 850.0

INSTRUCTIONS = (
    api.SEED_INSTRUCTIONS
    + "\n\nVolunteers often disagree, most of all on small, faint or blurry galaxies, so their votes are usually "
      "spread over several answers. Questions nobody was asked are left out of an answer.\n"
      "Reply at once with the lines in exactly this format and nothing else (no reasoning, no explanation), each "
      "N a whole number from 0 to 100, the numbers of each line adding up to 100:\n"
    + "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        try:
            text = api.ask(self.predict, image)
        except Exception:
            text = ""
        return api.result(api.clip(api.normalise(api.parse(text or ""))))


def as_demo(ex):
    return dspy.Example(image=ex.image, galaxy_id=ex.galaxy_id, **{OUT: ex.answer}).with_inputs("image")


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
    n_dev = min(24, max(4, len(pool) // 2))
    devset = [ex.with_inputs("image") for ex in pool[:n_dev]]
    rest = [ex for ex in pool[n_dev:] if getattr(ex, "answer", None)]
    if not rest:
        return program
    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    start = time.time()
    try:
        best, best_score = program, score_of(evaluate(program))
    except Exception:
        return program
    last = time.time() - start
    tries = 0
    while tries < 12 and api.time_left() > 2.5 * last + 30:
        tries += 1
        try:
            cand = dspy.LabeledFewShot(k=1).compile(Program(), trainset=[as_demo(rng.choice(rest))])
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
