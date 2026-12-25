"""One short call per answer. The request names the question and the answer (on 'question' and 'choice' lines) and
asks for the share of that question's volunteers who chose the answer, as one digit on a 0 to 9 scale: 0 is none of
them, 9 is all of them, each step one ninth. The value is the expected value over the probabilities of the ten
digit tokens (digit d stands for the share d/9), so the readout is the model's mean, not its greedy mode. Each
question's values are divided by their sum and clipped.

14daaefa7240 read P(letter) but trained on a single hash-drawn letter per question and galaxy. Such targets are
right only on average and very noisy for one galaxy, and in 1200 s it collapsed to a constant. Here the target
is deterministic: the digit round(9 x share). Every training pair carries that galaxy's own share, while the
digit probabilities still spread to the model's uncertainty, which the expected value reads.

Walking the tree: follow an answer whose value is above 0 or unread. With the stand-in model, an answer whose share
rounds to digit 0 has value 0, so training is spent on questions the volunteers were really led to. When scoring,
every digit has some probability, so all 30 calls are made. Each call is short (two tokens at most), and 224 px
keeps the image tokens few. 14daaefa7240 made 3,000 such calls at 320 px in 165 s, so 9,000 at 224 px should
fit well within the limit.
"""

import re

import dspy

from search import program_api as api

IDEA = ("Per-answer call, reply = one digit 0-9 (share in ninths), trained on the deterministic digit "
        "round(9*share), value = expected digit/9 from token probabilities; tree walk; 224 px, batch 16, vision LoRA.")

CONFIG = {"image_size": 224, "lora_rank": 32, "train_vision": True, "lr": 0.0003, "batch_size": 16,
          "grad_checkpoint": True, "warmup_steps": 30}

DIGITS = "0123456789"
TOP = len(DIGITS) - 1
OPTIONS = list(DIGITS)


def nice(name):
    return name.replace("-", " ")


def parents(question):
    return [(pq, pa) for (pq, pa), follows in api.FOLLOW_UP.items() if question in follows]


def context(question):
    ps = parents(question)
    if not ps:
        return ""
    said = " or ".join(f"'{nice(a)}' to '{nice(p)}'" for p, a in ps)
    return f" This question was asked only of volunteers who had answered {said}."


def instructions(question):
    answers = ", ".join(f"'{a}'" for a in api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            f"Galaxy Zoo volunteers were asked '{nice(question)}' with the possible answers {answers}."
            f"{context(question)} Each volunteer chose exactly one answer. Rate the share of the volunteers asked "
            "this question who chose the answer named on the 'choice' line, on a scale from 0 to 9: 0 means none "
            "of them, 9 means all of them, and each step is one ninth of the volunteers. Reply with only that one "
            "digit.")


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


def target_reply(request_text, fractions):
    """Every request names one question on its 'question: <id>' line and one of its answers on its
    'choice: <id>' line. It gets one digit: round(9 x share), where share is the volunteers' share of that answer
    (the question's fractions clipped to [0, 1] and divided by their sum). For a question nobody was asked for this
    galaxy (fractions None), or whose fractions sum to 0, the share is the equal share 1/k of its k answers. A
    request whose question or answer is not recognised gets "0"."""
    q = field(request_text, "question")
    a = field(request_text, "choice")
    if q not in api.QUESTIONS or a not in api.QUESTIONS[q]:
        return "0"
    share = shares_of(q, fractions)[api.QUESTIONS[q].index(a)]
    return DIGITS[int(round(TOP * share))]
