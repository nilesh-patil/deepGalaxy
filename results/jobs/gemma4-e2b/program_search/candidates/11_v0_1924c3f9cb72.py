"""Two requests per galaxy. The first asks for a short description of what the image shows (smoothness, disk,
edge-on, arms, bar, bulge, roundness, anything odd), capped at 100 new tokens. The second sends the image again
with that description as an input field and asks for the ten lines of whole percentages (capped at 300 tokens),
read with api.parse, divided per question by their sum and clipped. The optimisation step hands over the
zero-shot program, then searches both instructions with zero-shot dspy.MIPROv2 (no demos; proposer as prompt
model, minibatch trials sized from a timed evaluation); if MIPROv2 cannot run, dspy.COPRO is used instead."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Describe-then-answer: a short visual description call feeds a ten-line percentage call; both instructions chosen by zero-shot MIPROv2 (COPRO fallback)."

DESC_TOKENS = 100
ANSWER_TOKENS = 300
N_DEV = 24
N_TRAIN = 200
N_CANDIDATES = 6
MINIBATCH = 12

DESCRIBE_TEXT = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Describe in at most three short "
                 "sentences what a Galaxy Zoo volunteer would notice: is it smooth or does it show a disk or "
                 "features, or is it a star or artifact; is a disk seen edge-on; any spiral arms (how many, how "
                 "tightly wound); any bar; how big the central bulge looks; how round it is; anything odd such as "
                 "a ring, dust lane, merger or irregular shape. Say how clear or faint the image is. Describe only "
                 "what you see.")


def answer_text():
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, with a description written by someone "
            "looking at the same image. Galaxy Zoo volunteers answered up to ten questions about it. Using the "
            "image and the description, estimate for every question what percentage of the volunteers who were "
            "asked it chose each answer. Volunteers seldom all agree, and small or faint galaxies split them more "
            "evenly: unless the image is very clear, give the less likely answers a real share too. Reply with "
            "exactly these ten lines and nothing else, each N a whole number from 0 to 100, the numbers on each "
            "line adding up to 100:\n" + lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.describe = dspy.Predict(api.GalaxyVotes.with_instructions(DESCRIBE_TEXT), max_tokens=DESC_TOKENS)
        signature = api.GalaxyVotes.with_instructions(answer_text()).append(
            "description", dspy.InputField(desc="what the image shows"), type_=str)
        self.answer = dspy.Predict(signature, max_tokens=ANSWER_TOKENS)

    def forward(self, image):
        try:
            desc = api.ask(self.describe, image) or ""
        except Exception:
            desc = ""
        desc = " ".join(desc.split())[:700] or "(none)"
        try:
            reply = api.ask(self.answer, image, description=desc)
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


def run_mipro(program, trainset, devset, n_trials, minibatch):
    tele = dspy.MIPROv2(metric=score_metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                        num_candidates=N_CANDIDATES, num_threads=16, max_bootstrapped_demos=0,
                        max_labeled_demos=0, init_temperature=1.0, verbose=False, seed=0)
    kwargs = dict(trainset=trainset, valset=devset, num_trials=n_trials, minibatch=True,
                  minibatch_size=minibatch, minibatch_full_eval_steps=4, program_aware_proposer=False,
                  data_aware_proposer=False, tip_aware_proposer=True, fewshot_aware_proposer=False)
    try:
        return tele.compile(program, requires_permission_to_run=False, **kwargs)
    except TypeError:
        return tele.compile(program, **kwargs)


def run_copro(program, devset):
    tele = dspy.COPRO(prompt_model=api.proposer_lm(), metric=score_metric, breadth=4, depth=2,
                      init_temperature=1.0)
    return tele.compile(program, trainset=devset[:12],
                        eval_kwargs=dict(num_threads=16, display_progress=False))


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(N_DEV, max(4, len(pool) // 2))
    devset, trainset = pool[:n_dev], pool[n_dev:n_dev + N_TRAIN]
    if len(trainset) < 3:
        return program

    start = time.time()
    try:
        evaluate(program, devset)
    except Exception:
        return program
    t_full = time.time() - start

    minibatch = min(MINIBATCH, n_dev)
    t_trial = t_full * minibatch / n_dev + 2.0
    left = api.time_left() - 60 - 120
    if left < 60:
        return program
    n_trials = max(3, min(40, int(left / (1.5 * t_trial))))

    try:
        best = run_mipro(program, trainset, devset, n_trials, minibatch)
    except Exception:
        try:
            best = run_copro(program, devset)
        except Exception:
            return program
    api.handover(best)
    return best
