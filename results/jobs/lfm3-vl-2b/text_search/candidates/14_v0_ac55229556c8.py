"""One short call per answer, walking the tree. The request names the question and the answer on 'question' and
'choice' lines and asks for that answer's share of the volunteers as one digit from 0 to 9 (digit d means d/9). The
value is the expected value over the ten digit tokens' probabilities. Each question's values are divided by their
sum and clipped.

The targets are stochastically rounded digits: floor(9s) or floor(9s)+1, the upper one with probability equal to
the fractional part, fixed by an arithmetic hash. So the expected digit/9 is the share without quantisation bias;
8a9bb5e74dc9 rounded instead.

This file goes in the resolution direction against 8a9bb5e74dc9's 224 px. At 320 px, spiral arms, bars and bulges
keep about twice the pixels. The config is batch 8 × accumulation 2 with gradient checkpointing, rank 32, vision
LoRA, lr 3e-4; 14daaefa7240 trained single-token replies with exactly this config without running out of memory.
Scoring is 9,000 short calls. 14daaefa7240 made 3,000 at 320 px in 165 s, so this should take about 500 s.
"""

import math
import re

import dspy

from search import program_api as api

IDEA = ("Per-answer dithered digit 0-9, expected-value readout, at 320 px (batch 8x2, checkpointing, vision LoRA, "
        "lr 3e-4): the resolution direction of the best route.")

CONFIG = {"image_size": 320, "lora_rank": 32, "train_vision": True, "lr": 0.0003, "batch_size": 8,
          "grad_accum": 2, "grad_checkpoint": True, "warmup_steps": 30}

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
