"""The single ten-line call with an answer-only instruction, rewritten by dspy.COPRO.

GEPA on the single call handed over nothing: one evaluation of the long-reply prompt took most of the clock.
This program asks for the ten lines at once with no reasoning, so replies are short. The optimisation step
hands over the program as written, times one evaluation on 12 pool galaxies, and runs dspy.COPRO (breadth 3,
depth 1, api.proposer_lm() proposing) only if that fits the time left. COPRO's program is handed over only if
it scores at least as well on the held-out pool galaxies and its latency, scaled to 300 galaxies, stays well
inside the scoring limit.
"""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single answer-only ten-line call; COPRO (breadth 3, depth 1) rewrites the instruction; latency-checked handover."

SCORING_CAP = 900.0

INSTRUCTIONS = (
    api.SEED_INSTRUCTIONS
    + "\n\nVolunteers often disagree, most of all on small, faint or blurry galaxies, so their votes are usually "
      "spread over several answers; give one answer nearly all the votes only when the image leaves no doubt. "
      "For a follow-up question, give the split among the volunteers who were asked it.\n"
      "Reply at once with exactly these ten lines and nothing else (no reasoning, no explanation), each N a whole "
      "number from 0 to 100, the numbers of each line adding up to 100:\n"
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
    n = min(12, max(4, len(pool) // 2))
    fitset = pool[:n]
    devset = pool[n:2 * n] or fitset
    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    try:
        base, latency = timed(evaluate, program)
    except Exception:
        return program
    latency = max(1.0, latency)
    if api.time_left() < 6 * latency + 120:
        return program
    try:
        copro = dspy.COPRO(prompt_model=api.proposer_lm(), metric=api.metric, breadth=3, depth=1,
                           init_temperature=1.0, track_stats=False)
        best = copro.compile(program, trainset=fitset,
                             eval_kwargs=dict(num_threads=16, display_progress=False))
    except Exception:
        return program
    if best is None or api.time_left() < 1.5 * latency + 10:
        return program
    try:
        s, took = timed(evaluate, best)
    except Exception:
        return program
    if s >= base and took * 300 / len(devset) <= SCORING_CAP:
        api.handover(best)
        return best
    return program
