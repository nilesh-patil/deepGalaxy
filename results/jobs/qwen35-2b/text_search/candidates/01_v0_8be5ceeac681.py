"""The single call of the earlier stage (stored prompt, ten-line format, standard parser), now with labelled pool
galaxies placed before the question as user/assistant turns so the model sees what real vote fractions look like.
The example sets are chosen by dspy.BootstrapFewShotWithRandomSearch (labelled demos only) on a pool subset,
with the number of candidate sets sized to the clock. Replies are divided per question by their sum and clipped."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Stored single-call prompt plus labelled example galaxies (multi-image few-shot), example sets chosen by random search on the pool."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def as_demo(ex, out_name):
    if out_name != "answer":
        ex = ex.copy(**{out_name: ex.answer})
    return ex.with_inputs("image")


def optimise(program):
    api.handover(program)
    out_name = list(api.GalaxyVotes.output_fields.keys())[0]
    pool = [as_demo(ex, out_name) for ex in api.pool()]
    random.Random(1).shuffle(pool)
    n = len(pool)
    short = api.time_left() < 600 or n < 100
    if short:
        n_val = max(4, n // 2)
        valset, trainset = pool[:n_val], pool[n_val:]
    else:
        valset, trainset = pool[:32], pool[32:332]

    try:
        start = time.time()
        dspy.Evaluate(devset=valset, metric=api.metric, num_threads=16, display_progress=False)(program)
        per_eval = max(5.0, time.time() - start) * 1.6  # demos make requests longer
        budget = api.time_left() * 0.7
        n_cand = int(budget / per_eval) - 3
        if n_cand < 1:
            return program
        n_cand = min(n_cand, 12)
        opt = dspy.BootstrapFewShotWithRandomSearch(metric=api.metric, max_bootstrapped_demos=0,
                                                    max_labeled_demos=3, num_candidate_programs=n_cand,
                                                    num_threads=16)
        best = opt.compile(program, trainset=trainset, valset=valset)
    except Exception:
        return program
    api.handover(best)
    return best


# --- added for variant B (by hand, before the search; nothing above this line changed) ---------------------------
import random as _b_random
import re as _b_re

# The config of the text-route round the model's stage b adapter came from (the config of round 1 of the config search (stage b's round); fields of variant B only).
CONFIG = {'image_size': 448, 'processor_kwargs': {}, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0002, 'batch_size': 4, 'grad_accum': 2, 'grad_checkpoint': False, 'augment': 'flip_rot90', 'warmup_steps': 20, 'weight_decay': 0.0, 'seed': 0}


def _b_shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def _b_line(question, fractions):
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], _b_shares(question, fractions)))


def _b_ten_lines(fractions):
    return "\n".join(_b_line(q, fractions) for q in api.QUESTIONS)


def target_reply(request_text, fractions):
    """Every request of this program asks for the ten-line reply, so the target is always the ten lines
    "<question>: <answer>=N ..." in the order of the questions, N the volunteers' percentage rounded to a whole
    number. A question nobody was asked for this galaxy (its fractions are None) gets equal shares (100 split
    evenly, rounded)."""
    return _b_ten_lines(fractions)
