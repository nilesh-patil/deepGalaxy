"""One request per galaxy. The model first writes a short description of what it actually sees (smooth or
featured, edge-on, arms, bar, bulge, odd features), then a line ANSWER and the ten-line percentages. Only the text
after the last ANSWER marker is read with the standard parser. Each question's values are divided by their sum
and clipped. The optimisation step hands over the program as written. It then tries single bootstrapped demos
(the model's own description and answer on a pool galaxy, kept by BootstrapFewShot only when it scored well).
Each is compared on a held-out slice of the pool, and every improvement is handed over."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single call: describe the galaxy first, then the ten lines after an ANSWER marker (parsed after it); optional bootstrapped self-demo chosen on held-out pool galaxies."

INSTRUCTIONS = (
    "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to ten "
    "questions about its shape.\n"
    "First, in two or three short sentences, describe what you actually see in this particular image: is it a "
    "smooth featureless blob or does it show a disk, structure or features; how round or elongated it is; whether "
    "a disk is seen edge-on; whether there are spiral arms (how many, how tightly wound), a bar, a central bulge "
    "(how big), or anything odd such as a ring, dust lane, merger or irregular shape.\n"
    "Then write a line with the single word ANSWER, and below it estimate, from what you described, what "
    "percentage of volunteers chose each answer, in exactly these ten lines, each N a whole number from 0 to 100 "
    "and the numbers on each line adding up to 100:\n"
    + "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
)

MARKER = "ANSWER"


def answer_part(text):
    if not isinstance(text, str):
        return ""
    idx = text.rfind(MARKER)
    if idx < 0:
        return text
    return text[idx + len(MARKER):].lstrip(" :*#\t\r\n")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        reply = api.ask(self.predict, image)
        return api.result(api.clip(api.normalise(api.parse(answer_part(reply)))))


def closeness(gold, pred, trace=None):
    return 1.0 - api.galaxy_rmse(gold, api.values_of(pred))


def score_of(prog, held):
    ev = dspy.Evaluate(devset=held, metric=closeness, num_threads=16, display_progress=False,
                       display_table=False, max_errors=100000)
    res = ev(prog)
    return float(getattr(res, "score", res))


def optimise(program):
    api.handover(program)
    best = program
    try:
        pool = api.pool()
        rng = random.Random(0)
        rng.shuffle(pool)
        if len(pool) < 8:
            return best
        n_held = min(32, len(pool) // 2)
        held, rest = pool[:n_held], pool[n_held:]

        t0 = time.time()
        best_score = score_of(program, held)
        per_eval = 2.0 * (time.time() - t0) + 10.0

        trial = 0
        while api.time_left() > 1.5 * per_eval + 30:
            trial += 1
            chunk = rng.sample(rest, min(8, len(rest)))
            boot = dspy.BootstrapFewShot(metric=api.metric, metric_threshold=0.8, max_bootstrapped_demos=1,
                                         max_labeled_demos=0, max_rounds=1)
            cand = boot.compile(program, trainset=chunk)
            if not getattr(cand.predict, "demos", None):
                continue
            t1 = time.time()
            s = score_of(cand, held)
            per_eval = max(per_eval, 1.2 * (time.time() - t1) + 10.0)
            if s > best_score:
                best_score, best = s, cand
                api.handover(best)
    except Exception:
        pass
    api.handover(best)
    return best
