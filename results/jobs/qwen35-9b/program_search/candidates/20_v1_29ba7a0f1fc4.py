"""The stored single call, a plain mean of the greedy reply and as many sampled replies as the clock allows,
and an optional switch that turns off the model's hidden reasoning.

Three sampled replies of the ten-line call ran past the scoring clock, because each reply is long: even
answer-only prompts took nearly as long as the stored one, which points to hidden reasoning. Here each galaxy
first gets the greedy reply. The program measures how long that call took and asks for as many further
sampled replies (T=0.7, seeds set by the harness) as fit in a fixed per-galaxy share of the scoring time:
* a long-reasoning call gets none and behaves like the stored call;
* a short reply gets up to four.
The values are the plain mean of the parsed replies, place by place. Each question is then divided by its sum
and clipped.

The optimisation step hands over the stored program. It then compares it on pool galaxies (dspy.Evaluate,
api.metric) with the same prompt ending in the "/no_think" switch, which can make replies short so more
samples fit. It also tries that prompt with a request to reply with the lines only. A variant is handed over
only if it scores better and its measured latency is no worse than the stored call's.

Fix for the short trial: the comparisons in the optimisation step use the greedy call only (no extra
samples), each evaluation runs in a background thread with a deadline taken from api.time_left() and is
abandoned when it would overrun, and the per-galaxy time share is smaller.
"""

import random
import threading
import time

import dspy

from search import program_api as api

IDEA = "Stored prompt (optionally with /no_think) + plain mean of greedy reply and extra sampled replies, count set per galaxy from its measured call time; variant chosen on pool."

SLOT_BUDGET = 32.0
MAX_EXTRA = 4
SAFETY = 20.0

NO_THINK = "\n\n/no_think"
LINES_ONLY = ("\n\nReply with the lines of the answer format only, one per question, with no reasoning or "
              "explanation.\n/no_think")


def base_prompt():
    return api.stored_prompt() or api.SEED_INSTRUCTIONS


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(base_prompt()))
        self._greedy_only = False

    def forward(self, image):
        replies = []
        start = time.time()
        try:
            text = api.ask(self.predict, image)
        except Exception:
            text = ""
        took = max(0.5, time.time() - start)
        if text:
            replies.append(api.parse(text))
        extra = 0 if self._greedy_only else min(MAX_EXTRA, int((SLOT_BUDGET - took) // took))
        if extra >= 1:
            try:
                samples = api.ask_samples(self.predict, image, extra, temperature=0.7)
            except Exception:
                samples = []
            replies += [api.parse(s) for s in samples if s]
        if not replies:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        # plain mean of the repeated replies, then each question divided by its sum, then clipped
        return api.result(api.clip(api.normalise(api.mean(replies))))


def with_text(text, greedy_only=False):
    prog = Program()
    prog.predict.signature = prog.predict.signature.with_instructions(text)
    prog._greedy_only = greedy_only
    return prog


def score_of(res):
    s = getattr(res, "score", res)
    try:
        return float(s)
    except Exception:
        return float("-inf")


def timed(evaluate, prog):
    """Run the evaluation in a daemon thread; give up (None) if it would run past the clock."""
    limit = api.time_left() - SAFETY
    if limit <= 0:
        return None
    box = {}

    def run():
        try:
            box["score"] = score_of(evaluate(prog))
        except Exception:
            box["score"] = float("-inf")

    start = time.time()
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=limit)
    if worker.is_alive() or "score" not in box:
        return None
    return box["score"], time.time() - start


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    devset = pool[:min(32, len(pool))]
    if not devset:
        return program
    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    stem = base_prompt()
    res = timed(evaluate, with_text(stem, greedy_only=True))
    if res is None:
        return program
    base, base_took = res
    base_took = max(1.0, base_took)
    best, best_score = program, base
    for extra in (NO_THINK, LINES_ONLY):
        if api.time_left() < 1.3 * base_took + 30 + SAFETY:
            break
        res = timed(evaluate, with_text(stem + extra, greedy_only=True))
        if res is None:
            break
        s, took = res
        if took > 1.05 * base_took + 10:
            continue
        if s > best_score:
            best, best_score = with_text(stem + extra), s
            api.handover(best)
    return best
