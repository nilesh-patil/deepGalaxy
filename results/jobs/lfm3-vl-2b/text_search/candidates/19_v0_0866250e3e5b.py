"""Two kinds of call per question, from one adapter, averaged.

* Letter calls: two panel volunteers ('volunteer: 1', '2'), reply one answer letter, value P(letter). The
  training letters are stratified draws, u = (i + h) / 2 on the cumulative shares, with one hash h per question
  and galaxy.
* Digit calls: one per answer ('choice: <id>'), reply one digit 0 to 9 (d means d/9), value the expected digit
  over the digit tokens' probabilities. The training digits are hash-dithered (stochastic rounding of 9 x share),
  as in f09fd44805a3.

The two best files (a66159f00f0a 0.2390, letters; f09fd44805a3 0.2394, digits) read the share in two different
ways: a distribution over a question's answers versus a rating of one answer. Their errors should be partly
independent. Each question's digit values are first divided by their sum, so they are on the letters' scale. The
three per-question lists (two letter calls and the normalised digits) are then plain-averaged with api.mean,
divided by their sum and clipped. The tree walk follows an answer whose averaged value is above 0, or every answer
if nothing was read.

224 px keeps the 50 short calls per galaxy (15,000 in all) near 650 to 720 s, at the rates the digit runs showed.
"""

import math
import re

import dspy

from search import program_api as api

IDEA = ("Ensemble of two readouts from one adapter: 2-volunteer stratified letter panel P(letter) + per-answer "
        "dithered digit expectation, plain mean per question; 224 px, vision LoRA, batch 16.")

CONFIG = {"image_size": 224, "lora_rank": 32, "train_vision": True, "lr": 0.0003, "batch_size": 16,
          "grad_checkpoint": True, "warmup_steps": 30}

LETTERS = "ABCDEF"
PANEL = ("1", "2")
DIGITS = "0123456789"
TOP = len(DIGITS) - 1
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


def answer_list(question):
    return "; ".join(f"{LETTERS[i]} = {nice(a)}" for i, a in enumerate(api.QUESTIONS[question]))


def letter_instructions(question):
    return ("Galaxy image from the Sloan Digital Sky Survey, galaxy at the centre. Galaxy Zoo volunteers were asked "
            f"'{nice(question)}'.{context(question)} Each volunteer chose one of the answers on the 'answers' line; "
            "they agree when the galaxy is clear and disagree when it is unclear. The volunteer on the 'volunteer' "
            "line is one of a small panel. Reply with only the letter of the answer that volunteer chose.")


def digit_instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("Galaxy image from the Sloan Digital Sky Survey, galaxy at the centre. Galaxy Zoo volunteers were asked "
            f"'{nice(question)}' (answers: {answers}).{context(question)} Rate the share of the volunteers asked "
            "who chose the answer on the 'choice' line, from 0 (none) to 9 (all), each step one ninth. Reply with "
            "one digit.")


def letter_signature(question):
    return (api.GalaxyVotes.with_instructions(letter_instructions(question))
            .append("question", dspy.InputField(desc="the question the volunteers were asked"), type_=str)
            .append("answers", dspy.InputField(desc="the possible answers, each with its letter"), type_=str)
            .append("volunteer", dspy.InputField(desc="which volunteer of the panel"), type_=str))


def digit_signature(question):
    return (api.GalaxyVotes.with_instructions(digit_instructions(question))
            .append("question", dspy.InputField(desc="the question the volunteers were asked"), type_=str)
            .append("choice", dspy.InputField(desc="the answer whose share is rated"), type_=str))


def letter_value(probs, letter):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    p = probs.get(letter)
    if isinstance(p, (int, float)):
        return float(p)
    return api.NO_VALUE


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
        self.letters = {q: dspy.Predict(letter_signature(q)) for q in api.QUESTIONS}
        self.digits = {q: dspy.Predict(digit_signature(q)) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            answers = api.QUESTIONS[q]
            letters = list(LETTERS[:len(answers)])
            calls = []
            for n in PANEL:
                probs = api.ask_probabilities(self.letters[q], image, letters, max_tokens=2,
                                              question=q, answers=answer_list(q), volunteer=n)
                calls.append([letter_value(probs, l) for l in letters])
            digits = []
            for a in answers:
                probs = api.ask_probabilities(self.digits[q], image, list(DIGITS), max_tokens=2,
                                              question=q, choice=a)
                digits.append(scale_value(probs))
            digits = list(api.normalise(api.values({q: digits})))[api.question_slice(q)]
            calls.append(digits)
            vals = api.mean(calls)
            found[q] = vals
            read_any = any(v is not None for v in vals)
            for a, v in zip(answers, vals):
                if (not read_any) or (v is not None and v > 0):
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def field(request_text, name):
    found = re.findall(r"(?mi)^\s*" + name + r"\s*:\s*(\S+)\s*$", request_text or "")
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


def fraction_key(fractions):
    return ",".join("x" if v is None else "%.6f" % float(v) for v in fractions)


def stratified_index(question, volunteer, fractions, shares):
    h = unit(question + "|" + fraction_key(fractions))
    i = PANEL.index(volunteer) if volunteer in PANEL else 0
    u = (i + h) / len(PANEL)
    acc = 0.0
    for j, s in enumerate(shares):
        acc += s
        if u < acc:
            return j
    return len(shares) - 1


def dithered_digit(question, answer, fractions, share):
    x = TOP * min(1.0, max(0.0, share))
    low = min(TOP, int(math.floor(x)))
    frac = x - low
    if low >= TOP or frac <= 1e-9:
        return low
    key = question + "|" + answer + "|" + fraction_key(fractions)
    return low + 1 if unit(key) < frac else low


def target_reply(request_text, fractions):
    """Every request names one question on its 'question: <id>' line and is one of two kinds.

    A request with a 'choice: <answer>' line rates one answer. It gets one digit, a stochastic rounding of 9 x share
    (floor, or floor plus one with probability equal to the fractional part), decided by a fixed arithmetic hash of
    the question, the answer and the 30 fractions.

    A request with a 'volunteer: <n>' line (n = 1, 2) and lettered answers gets one letter, a stratified draw. One
    hash h in [0, 1) of the question and the 30 fractions is fixed, and volunteer n takes the answer whose
    cumulative share interval holds u = (n - 1 + h) / 2.

    In both kinds, share is the volunteers' share (fractions clipped to [0, 1] and divided by their sum). For a
    question nobody was asked for this galaxy (fractions None), or whose fractions sum to 0, the shares are the
    equal shares 1/k. There is no randomness, and the same arguments always give the same reply. A request whose
    question is not recognised gets "0", as does a choice request whose answer is not recognised. A request with
    neither line is drawn as volunteer "1"."""
    q = field(request_text, "question")
    if q not in api.QUESTIONS:
        return "0"
    shares = shares_of(q, fractions)
    a = field(request_text, "choice")
    if a is not None:
        if a not in api.QUESTIONS[q]:
            return "0"
        return DIGITS[dithered_digit(q, a, fractions, shares[api.QUESTIONS[q].index(a)])]
    n = field(request_text, "volunteer") or "1"
    return LETTERS[stratified_index(q, n, fractions, shares)]
