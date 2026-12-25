"""One request per galaxy with the stored optimised prompt and the standard ten-line parser, but with two
example galaxies from the pool placed before the question (image, then the vote fractions written out as the
assistant's answer). Each galaxy is answered alone today, so the model has nothing to compare it with and gives
everything the same answer. Seeing a clearly smooth and a clearly featured galaxy with their real fractions gives
it a reference.

The optimisation step: dspy.LabeledFewShot installs each candidate pair. Pairs are drawn mostly as one
smooth-dominated plus one featured-dominated pool galaxy, sometimes at random. Each pair is scored with
api.metric on held-out pool galaxies; the best program so far, zero-shot included, is handed over. If the
endpoint refuses several images, every candidate errors and the zero-shot program stays the one handed over.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Stored prompt with two image examples (a smooth and a featured pool galaxy with their fractions) before "
        "the question; LabeledFewShot pairs chosen by random search on api.metric over held-out pool galaxies.")

MAX_TRIES = 60


def signature():
    prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
    return api.GalaxyVotes.with_instructions(prompt)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(signature())

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def score_of(program, devset):
    ev = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    r = ev(program)
    s = getattr(r, "score", r)
    return float(s)


def as_demo(ex, in_name, out_name):
    d = ex.copy()
    if out_name != "answer":
        d[out_name] = ex.answer
    if in_name != "image":
        d[in_name] = ex.image
    return d


def share(ex, i):
    f = ex.fractions[api.question_slice(api.FIRST_QUESTION)]
    v = f[i]
    return v if isinstance(v, (int, float)) else -1.0


def optimise(program):
    api.handover(program)
    sig = program.predict.signature
    in_name = next(iter(sig.input_fields))
    out_name = next(iter(sig.output_fields))

    pool = api.pool()
    rng = random.Random(0)
    rng.shuffle(pool)
    n = len(pool)
    nval = min(40, max(4, n // 2))
    valset, rest = pool[:nval], pool[nval:]
    if len(rest) < 2:
        return program

    smooth = [e for e in rest if share(e, 0) >= 0.7]
    featured = [e for e in rest if share(e, 1) >= 0.6]

    best = program
    try:
        best_score = score_of(program, valset)
    except Exception:
        best_score = -math.inf

    margin = 40.0
    for tries in range(MAX_TRIES):
        if api.time_left() < margin:
            break
        started = time.time()
        if smooth and featured and tries % 3 != 2:
            pair = [rng.choice(smooth), rng.choice(featured)]
        else:
            pair = rng.sample(rest, 2)
        demos = [as_demo(e, in_name, out_name) for e in pair]
        try:
            cand = dspy.LabeledFewShot(k=len(demos)).compile(program, trainset=demos)
            s = score_of(cand, valset)
        except Exception:
            s = -math.inf
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)
        margin = max(margin, 1.5 * (time.time() - started) + 5.0)
    return best
