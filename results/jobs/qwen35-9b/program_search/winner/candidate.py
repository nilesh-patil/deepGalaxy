"""The stored single call with hand-written calibration notes appended; the best variant on the pool is kept.

The stored prompt's single call is the best program so far (0.2920), but its constant-answer score (0.2960)
is well above the score of the plain mean vote fractions (0.279). Most of its error is therefore bias:
splits that are too one-sided, and wrong base rates. Answer-only rewrites lost the model's reasoning and
scored worse. Here the stored prompt is kept whole, and short notes in words (no numbers) are appended:
* how split real votes are;
* which answers volunteers rarely choose;
* how follow-up questions count only the volunteers who reached them.

The optimisation step hands over the stored program. It scores it and each appended variant with
dspy.Evaluate and api.metric on the same pool galaxies. It hands over a variant only if it scores better and
its measured latency stays close to the stored call's, which is known to fit the scoring clock. Replies are
read by the standard parser, then each question is divided by its sum and clipped.
"""

import random
import time

import dspy

from search import program_api as api

IDEA = "Stored prompt + appended qualitative calibration notes (spread of votes, rare answers, follow-up meaning), variant chosen on pool by api.metric with latency guard."

SPREAD = (
    "\n\nCalibration note. Your numbers are compared with the real share of volunteers who chose each answer. "
    "Galaxy Zoo volunteers are many ordinary people looking at small, often blurry images, and they rarely all "
    "agree: even for a clear-cut galaxy a minority usually picks another answer, and for a faint or small galaxy "
    "the votes are spread widely. Give one answer all the votes only when the image leaves no doubt at all; when "
    "you are unsure between answers, give them similar shares."
)

PRIORS = (
    "\n\nWhat volunteers usually answer. 'artifact' is rare; it gets many votes only for a star, a satellite "
    "trail or a broken image. Most galaxies are not seen edge-on. Most disk galaxies show no clear bar, so 'no' "
    "usually gets the larger share for the bar question. Small, faint or distant galaxies look smooth to most "
    "volunteers even when they are disks. Mergers and strong disturbances are rare, so the answer saying there "
    "is none usually leads. A follow-up question counts only the volunteers who reached it: they had already "
    "seen the feature that led there, so their split leans toward it (volunteers asked about spiral arms had "
    "mostly seen a disk)."
)


def base_prompt():
    return api.stored_prompt() or api.SEED_INSTRUCTIONS


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(base_prompt()))

    def forward(self, image):
        try:
            text = api.ask(self.predict, image)
        except Exception:
            text = ""
        return api.result(api.clip(api.normalise(api.parse(text or ""))))


def with_text(text):
    prog = Program()
    prog.predict.signature = prog.predict.signature.with_instructions(text)
    return prog


def score_of(res):
    s = getattr(res, "score", res)
    try:
        return float(s)
    except Exception:
        return float("-inf")


def timed(evaluate, prog):
    start = time.time()
    s = score_of(evaluate(prog))
    return s, time.time() - start


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    devset = pool[:min(48, len(pool))]
    if not devset:
        return program
    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    try:
        base, base_took = timed(evaluate, program)
    except Exception:
        return program
    base_took = max(1.0, base_took)
    best, best_score = program, base
    stem = base_prompt()
    for extra in (SPREAD + PRIORS, PRIORS, SPREAD):
        if api.time_left() < 1.4 * base_took + 30:
            break
        try:
            cand = with_text(stem + extra)
            s, took = timed(evaluate, cand)
        except Exception:
            continue
        if took > 1.1 * base_took + 15:
            continue
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
