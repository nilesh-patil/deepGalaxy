"""Thirty short calls per galaxy, one per answer, walked along the question tree. Each call is read as the expected
value of the first written digit over the digit-token probabilities (0 = none of the volunteers asked, 9 = all of
them). The request text and the round(9 x share) target are those of the best candidate so far.

This run changes the update schedule. Every run so far took about 1,000 optimiser steps of 16 pairs in 20 minutes,
and saw well under one pass over the training galaxies. The best run gained from a larger step size, which says
the adapter is limited by how far it moves, not by gradient noise. Halving the batch to 8, with no accumulation,
gives roughly twice as many steps in the same clock. The learning rate is 4e-4, a little below the best run's
5e-4, because each step is noisier. Rank 32 is kept. Pairs are short (one 384 px tile, a short line and one
target token), so memory is no concern.

A question's values are divided by their sum and clipped. A place where no digit had any probability stays without
a value."""

import math

import dspy

from search import program_api as api

IDEA = ("Best readout (30 expected digits, tree walk, round targets) with twice the optimiser updates: batch 8, no "
        "accumulation, LoRA rank 32, lr 4e-4, warmup 60; 384 px.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lora_rank': 32, 'lora_layers': 'all',
          'lr': 0.0004, 'batch_size': 8, 'grad_accum': 1, 'warmup_steps': 60, 'augment': 'flip_rot90'}

DIGITS = [str(d) for d in range(10)]


def marker(question, answer):
    return "[question=" + question + " answer=" + answer + "]"


def instruction(question, answer):
    return ("SDSS galaxy. Galaxy Zoo volunteers asked '" + question + "' chose among: "
            + ", ".join(api.QUESTIONS[question]) + ". How many chose '" + answer + "'? One digit, 0 none to 9 "
            "all; - if nobody was asked.\n" + marker(question, answer))


def key(question, answer):
    return question + "/" + answer


def expected_level(reply):
    """Expected value of the stated 0..9 scale (digit d = d/9 of the volunteers) over the digit-token
    probabilities, taken over the digits only; None where no digit has probability."""
    probs = reply
    if isinstance(reply, dict):
        for name in ("probabilities", "probs"):
            if isinstance(reply.get(name), dict):
                probs = reply[name]
    if not isinstance(probs, dict):
        return api.NO_VALUE
    clean = {}
    for k, v in probs.items():
        try:
            p = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(p) or p <= 0:
            continue
        name = str(k).strip()
        clean[name] = clean.get(name, 0.0) + p
    total, level = 0.0, 0.0
    for d in DIGITS:
        p = clean.get(d, 0.0)
        total += p
        level += p * int(d)
    if total <= 0:
        return api.NO_VALUE
    return level / total / 9.0


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a)))
                    for q, a in api.ANSWERS}

    def read(self, question, image):
        answers = api.QUESTIONS[question]
        vals = []
        for i, a in enumerate(answers):
            try:
                reply = api.ask_probabilities(self.ask[key(question, a)], image, options=DIGITS + ["-"],
                                              max_tokens=1)
            except Exception:
                reply = None
            v = expected_level(reply)
            if v is None and i == 0:
                return [api.NO_VALUE] * len(answers)
            vals.append(v)
        return vals

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = self.read(q, image)
            found[q] = vals
            if any(v is not None for v in vals):
                for a in api.QUESTIONS[q]:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.clip(api.values(found)))))


def shares(question, fractions):
    """The volunteers' shares of one question (clipped, divided by their sum); None when nobody was asked it."""
    values = list(fractions[api.question_slice(question)])
    if not values or any(v is None for v in values):
        return None
    values = [min(1.0, max(0.0, float(v))) for v in values]
    total = sum(values)
    if total <= 0:
        return None
    return [v / total for v in values]


def target_reply(request_text, fractions):
    """Each request names one (question, answer) by its marker "[question=<q> answer=<a>]" in request_text. The
    target is the single digit round(9 x share), where share is the volunteers' share of that answer: 0 = none
    of those asked, 9 = all of them. When nobody was asked the question (its fractions are None), or the
    request names no answer, the target is "-"."""
    text = str(request_text or "")
    for q, a in api.ANSWERS:
        if marker(q, a) in text:
            s = shares(q, fractions)
            if s is None:
                return "-"
            return str(int(round(9 * s[api.QUESTIONS[q].index(a)])))
    return "-"
