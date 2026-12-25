"""One short call per answer, walking the tree. Each request names the question and the answer on 'question' and
'choice' lines; the reply is one digit from 0 to 9 (d means the share d/9). The value is the expected value over the
digit tokens' probabilities. Each question's values are divided by their sum and clipped. The targets are
hash-dithered digits (stochastic rounding of 9 x share), so the expected digit/9 is the share without quantisation
bias.

This file goes in the throughput direction. 8a9bb5e74dc9 trained only 403 optimiser steps of 16, about 6,400
requests, in its 1200 s. Its loss was still 0.52, so it was far from converged. The vision tower's LoRA and
gradient checkpointing are what make those steps slow. Here the vision tower is frozen (its features of a centred
galaxy are already general), no activation is recomputed, and the language model gets a rank-64 adapter with lr 5e-4.
Batch 8 × accumulation 2 keeps the effective batch at 16 within memory without checkpointing: e318f30f328a ran out
at batch 16 with vision training at 256 px.
"""

import math
import re

import dspy

from search import program_api as api

IDEA = ("Per-answer dithered digit 0-9 with expected-value readout; vision tower frozen, rank-64 LM LoRA, no "
        "checkpointing, lr 5e-4, 224 px batch 8x2: many more steps in the 1200 s clock.")

CONFIG = {"image_size": 224, "lora_rank": 64, "lora_layers": "all", "train_vision": False, "lr": 0.0005,
          "batch_size": 8, "grad_accum": 2, "grad_checkpoint": False, "warmup_steps": 30}

DIGITS = "0123456789"
TOP = len(DIGITS) - 1
OPTIONS = list(DIGITS)
MODULUS = 2147483647


def nice(name):
    return name.replace("-", " ")


def parents(question):
    return [(pq, pa) for (pq, pa), follows in api.FOLLOW_UP.items() if question in follows]


def context(question):
    ps = parents(question)
    if not ps:
        return ""
    said = " or ".join(f"'{nice(a)}' to '{nice(p)}'" for p, a in ps)
    return f" Asked only of volunteers who had answered {said}."


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("Galaxy image from the Sloan Digital Sky Survey, galaxy at the centre. Galaxy Zoo volunteers were asked "
            f"'{nice(question)}' (answers: {answers}).{context(question)} Rate the share of the volunteers asked "
            "who chose the answer on the 'choice' line, from 0 (none) to 9 (all), each step one ninth. Reply with "
            "one digit.")


def signature(question):
    return (api.GalaxyVotes.with_instructions(instructions(question))
            .append("question", dspy.InputField(desc="the question the volunteers were asked"), type_=str)
            .append("choice", dspy.InputField(desc="the answer whose share is rated"), type_=str))


def scale_value(probs):
    """Expected value over the digit tokens, digit d standing for the share d/9; None if no digit was read."""
    if not isinstance(probs, dict):
        return api.NO_VALUE
    mass = 0.0
    acc = 0.0
    for i, d in enumerate(DIGITS):
        p = probs.get(d)
        if isinstance(p, (int, float)) and p > 0:
            mass += float(p)
            acc += i * float(p)
    if mass <= 0:
        return api.NO_VALUE
    return acc / (mass * TOP)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.per_question = {q: dspy.Predict(signature(q)) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = []
            for a in api.QUESTIONS[q]:
                probs = api.ask_probabilities(self.per_question[q], image, OPTIONS, max_tokens=2,
                                              question=q, choice=a)
                vals.append(scale_value(probs))
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def field(request_text, name):
    found = re.findall(r"(?mi)^\s*" + name + r"\s*:\s*(\S+)", request_text or "")
    return found[-1].strip("'\"") if found else None


def shares_of(question, fractions):
    values = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, float(v))) for v in values]
    s = sum(values)
    return [v / s for v in values] if s > 0 else [1.0 / k] * k


def unit(text):
    h = 7
    for ch in text:
        h = (h * 31 + ord(ch)) % MODULUS
    for step in range(3):
        h = (h * 48271 + 12345 + step) % MODULUS
    return h / MODULUS


def dithered_digit(question, answer, fractions, share):
    x = TOP * min(1.0, max(0.0, share))
    low = min(TOP, int(math.floor(x)))
    frac = x - low
    if low >= TOP or frac <= 1e-9:
        return low
    key = question + "|" + answer + "|" + ",".join("x" if v is None else "%.6f" % float(v) for v in fractions)
    return low + 1 if unit(key) < frac else low


def target_reply(request_text, fractions):
    """Every request names one question on its 'question: <id>' line and one of its answers on its
    'choice: <id>' line. It gets one digit, a stochastic rounding of 9 x share, where share is the volunteers' share
    of that answer (the question's fractions clipped to [0, 1] and divided by their sum). The digit is floor(9 x
    share), or that plus one with probability equal to the fractional part, decided by a fixed arithmetic hash of
    the question, the answer and the 30 fractions. There is no randomness, and the same arguments always give the
    same digit. For a question nobody was asked for this galaxy (fractions None), or whose fractions sum to 0, the
    share is the equal share 1/k of its k answers, dithered the same way. A request whose question or answer is
    not recognised gets "0"."""
    q = field(request_text, "question")
    a = field(request_text, "choice")
    if q not in api.QUESTIONS or a not in api.QUESTIONS[q]:
        return "0"
    share = shares_of(q, fractions)[api.QUESTIONS[q].index(a)]
    return DIGITS[dithered_digit(q, a, fractions, share)]
