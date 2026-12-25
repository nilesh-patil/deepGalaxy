"""Two calls per galaxy. First the model writes a short observation of the galaxy: shape, disk, arms, bar,
bulge, oddities. Then it answers the stored ten-line prompt with the image and those notes. The reply is read
with the standard parser, divided by its sum per question and clipped. Asked straight away, the model gives
every galaxy the same numbers. Writing down what is visible first should make the answer depend on the image.

The optimisation step runs dspy.GEPA (the proposer as reflection model) on both instructions. It works in
chunks sized from a measured rollout time and hands over after each chunk, as in d54473753138.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Describe-then-answer: one call writes observations of the galaxy, a second answers the stored ten-line "
        "prompt given the image and those notes; GEPA rewrites both instructions in time-sized chunks.")

DESCRIBE = ("Look carefully at the galaxy at the centre of this Sloan Digital Sky Survey image and describe what is "
            "visible, in at most 60 words: its overall shape (completely round, oval, elongated, cigar-like, or a thin "
            "edge-on streak); whether it is a smooth featureless blob or shows a disk; spiral arms (how many, how "
            "tightly wound); a bar through the centre; the size of the central bulge; dust lanes; anything odd "
            "(a ring, tidal tails, a merging neighbour, or a star or image defect instead of a galaxy). "
            "Say only what you can actually see, and say when something is unclear.")

NOTE = ("\n\nAn observer's notes on this galaxy follow the image as 'notes'. Use them together with the image: "
        "the estimates should reflect what is actually visible in this particular galaxy.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = (api.stored_prompt() or api.SEED_INSTRUCTIONS) + NOTE
        self.describe = dspy.Predict(api.GalaxyVotes.with_instructions(DESCRIBE))
        sig = api.GalaxyVotes.with_instructions(prompt).append(
            "notes", dspy.InputField(desc="an observer's notes on the galaxy in the image"), type_=str)
        self.answer = dspy.Predict(sig)

    def forward(self, image):
        notes = api.ask(self.describe, image).strip()[:1500]
        text = api.ask(self.answer, image, notes=notes)
        return api.result(api.clip(api.normalise(api.parse(text))))


def remaining():
    left = api.time_left()
    return 600.0 if math.isinf(left) else left


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(1).shuffle(pool)
    n = len(pool)
    nval = min(24, max(2, n // 3))
    valset = pool[:nval]
    trainset = pool[nval:nval + 300]
    if not trainset:
        return program

    probe = trainset[:16]
    per = 3.0
    try:
        t0 = time.time()
        dspy.Evaluate(devset=probe, metric=api.metric, num_threads=16, display_progress=False)(program)
        per = max((time.time() - t0) / max(1, len(probe)), 0.05)
    except Exception:
        pass

    best = program
    while True:
        left = remaining()
        calls = int(0.3 * left / per)
        if calls < nval + 15 or left < 60:
            break
        calls = min(calls, 600)
        try:
            gepa = dspy.GEPA(metric=api.metric, max_metric_calls=calls, reflection_lm=api.proposer_lm(),
                             reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=0)
            started = time.time()
            best = gepa.compile(best, trainset=trainset, valset=valset)
            api.handover(best)
            per = max(per, (time.time() - started) / max(1, calls))
        except Exception:
            break
    return best
