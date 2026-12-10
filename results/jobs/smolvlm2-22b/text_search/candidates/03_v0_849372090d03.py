"""Thirty short calls per galaxy, one per answer. Each request names one question and one of its answers. The
model replies with a single digit: on a scale from 0 (none of the volunteers asked) to 9 (all of them), how many
chose that answer. Or it writes "-" when nobody would have been asked the question.

The program reads the probabilities of the ten digit tokens for the first written token. It takes their expected
value on the stated scale: digit d stands for d/9 of the volunteers, and the probabilities are taken over the
digits only. A question's values are then divided by their sum and clipped.

Cross-entropy training on the binned share teaches a distribution over the bins. Its expectation estimates the
conditional mean vote fraction, which is what RMSE rewards; greedy text would give the mode. The "-" target for
unasked questions keeps those galaxies from pulling the digits toward any level. Reading over digits only makes
the value the level given that the question was asked.

Pairs are short (one 384 px tile, a short instruction, one target token). So a batch of 16 fits, and the 20
minutes of training see many galaxies. Scoring is prefill-bound (one new token per call)."""

import math

import dspy

from search import program_api as api

IDEA = ("One call per answer (30/galaxy): a single digit 0-9 (share of volunteers on a 0..9 scale, '-' if not "
        "asked); value = expected digit over the digit-token probabilities; short pairs, batch 16, 384 px tile.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lr': 0.0003, 'batch_size': 16, 'warmup_steps': 30,
          'augment': 'flip_rot90'}

DIGITS = [str(d) for d in range(10)]


def marker(question, answer):
    return "[question=" + question + " answer=" + answer + "]"


def instruction(question, answer):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers who reached the "
            "question '" + question + "' chose one of: " + answers + ". On a scale from 0 (none of them) to 9 (all "
            "of them), how many chose '" + answer + "'? Reply with a single digit from 0 to 9, or - if nobody "
            "would have been asked this question.\n" + marker(question, answer))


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

    def forward(self, image):
        vals = []
        for q, a in api.ANSWERS:
            try:
                reply = api.ask_probabilities(self.ask[key(q, a)], image, options=DIGITS, max_tokens=1)
            except Exception:
                reply = None
            vals.append(expected_level(reply))
        return api.result(api.clip(api.normalise(api.clip(vals))))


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
    of those asked, 9 = all of them. When nobody was asked the question (its fractions are None), or the request
    names no answer, the target is "-"."""
    text = str(request_text or "")
    for q, a in api.ANSWERS:
        if marker(q, a) in text:
            s = shares(q, fractions)
            if s is None:
                return "-"
            return str(int(round(9 * s[api.QUESTIONS[q].index(a)])))
    return "-"
