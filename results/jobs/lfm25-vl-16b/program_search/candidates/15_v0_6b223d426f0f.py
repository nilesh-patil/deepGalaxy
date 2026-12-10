"""One request per galaxy (the image, then the ten-line instruction), sampled several times with the seeds the
harness sets. Each reply is read with the standard parser and each question is divided by its sum. The plain mean
over the replies is taken place by place, then each question is divided by its sum and clipped. A place that no
reply gave stays without a value.

Greedy decoding collapses to the same ten lines for every galaxy. Sampling lets the replies spread, and their mean
is a softer estimate that can move with the image. The optimisation step hands over the program as written (the
stored optimised prompt). It then scores the program with the general seed instruction on held-out pool
galaxies, and hands that program over if it scores better."""

import random

import dspy

from search import program_api as api

IDEA = "Stored ten-line call sampled four times (temperature 0.7) and read as the plain mean of the parsed replies; stored vs seed instruction picked on held-out pool galaxies."

N_SAMPLES = 4
TEMPERATURE = 0.7


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, n=N_SAMPLES, temperature=TEMPERATURE)
        read = [api.normalise(api.parse(r)) for r in (replies or []) if isinstance(r, str)]
        if not read:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.mean(read))))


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
        if api.stored_prompt() is None:
            return best
        pool = api.pool()
        random.Random(0).shuffle(pool)
        held = pool[:min(40, len(pool))]
        if len(held) < 4:
            return best
        best_score = score_of(program, held)
        if api.time_left() < 200:
            return best
        cand = program.deepcopy()
        cand.predict.signature = cand.predict.signature.with_instructions(api.SEED_INSTRUCTIONS)
        s = score_of(cand, held)
        if s > best_score:
            best = cand
            api.handover(best)
    except Exception:
        pass
    api.handover(best)
    return best
