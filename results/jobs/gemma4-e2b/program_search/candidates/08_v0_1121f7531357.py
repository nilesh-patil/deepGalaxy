"""One request per galaxy in the ten-line format, with a new compact instruction (not the stored one, whose replies
ran long and collapsed to a constant) and replies capped at 300 new tokens; the standard parser, each question
divided by its sum, clipped. The optimisation step hands over the zero-shot program, then runs dspy.MIPROv2
instruction-only (no examples; proposer as prompt model) on pool galaxies with api.metric, with the number of
trials sized from a timed first evaluation."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Compact ten-line single call (capped reply) asking for galaxy-specific spread, instruction searched by MIPROv2 zero-shot on the pool."

MAX_REPLY = 300
N_DEV = 24
N_TRAIN = 120


def base_instructions():
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to "
            "ten questions about its shape. For every question, estimate the percentage of volunteers who chose "
            "each answer, judging from this image alone: how large and bright the galaxy looks, whether it is round "
            "or elongated, whether there is a disk, spiral arms, a bar or a central bulge, and whether anything is "
            "odd. Make the numbers depend on what you see in this particular image. Volunteers often disagree, so "
            "give the less likely answers some share unless the image is very clear. Reply with exactly these ten "
            "lines and nothing else, each N a whole number from 0 to 100, the numbers on a line adding up to 100:\n"
            + lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(base_instructions()), max_tokens=MAX_REPLY)

    def forward(self, image):
        try:
            reply = api.ask(self.predict, image)
        except Exception:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.parse(reply or ""))))


def score_metric(gold, pred, trace=None):
    return float(api.metric(gold, pred))


def evaluate(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=score_metric, num_threads=16,
                              display_progress=False, max_errors=len(devset) + 1)
    result = evaluator(program)
    value = getattr(result, "score", result)
    if isinstance(value, (tuple, list)):
        value = value[0]
    return float(value)


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(N_DEV, max(4, len(pool) // 2))
    devset, trainset = pool[:n_dev], pool[n_dev:n_dev + N_TRAIN]
    if len(trainset) < 2:
        return program

    start = time.time()
    try:
        evaluate(program, devset)
    except Exception:
        return program
    one_eval = max(time.time() - start, 1.0)

    minibatch = min(8, n_dev)
    per_trial = one_eval * minibatch / n_dev + one_eval / 4 + 5
    trials = int(0.5 * max(api.time_left() - 180, 0) / per_trial)
    trials = min(trials, 20)
    if trials < 3:
        return program

    kwargs = dict(trainset=trainset, valset=devset, num_trials=trials, minibatch=True,
                  minibatch_size=minibatch, minibatch_full_eval_steps=5,
                  data_aware_proposer=False, program_aware_proposer=False,
                  fewshot_aware_proposer=False, tip_aware_proposer=True,
                  requires_permission_to_run=False)
    try:
        tele = dspy.MIPROv2(metric=api.metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                            num_candidates=5, max_bootstrapped_demos=0, max_labeled_demos=0,
                            num_threads=16, init_temperature=1.0, verbose=False, track_stats=False)
        try:
            best = tele.compile(program, **kwargs)
        except TypeError:
            kwargs.pop("requires_permission_to_run", None)
            best = tele.compile(program, **kwargs)
    except Exception:
        return program
    api.handover(best)
    return best
