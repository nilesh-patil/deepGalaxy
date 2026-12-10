"""Thirty short calls per galaxy, one per answer. Each is read as the expected value of the first written digit
(0 = none of the volunteers asked, 9 = all of them) over the digit-token probabilities. This is the readout of
the best candidate so far.

Two changes aim at training efficiency, because 20 minutes saw only about 14k pairs, roughly 460 per answer.
(1) The questions are walked along the tree. A question's follow-ups are asked only when some answer of it got
digit probability. Under the training stand-in, a question nobody was asked has target "-", so its whole
subtree drops out of the training pairs instead of filling them with "-" targets. The trained model always gives
the digits some probability, so at scoring every question is still asked (30 calls). (2) The instruction is cut
to a short line, which makes each pair's prefill shorter and fits more steps into the 20 minutes.

A question's values are divided by their sum and clipped. A place where no digit had any probability stays
without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("Best readout (30 per-answer expected digits 0-9) with a tree walk that drops unasked subtrees from the "
        "training pairs and a short prompt; 384 px, batch 16.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lora_rank': 16, 'lr': 0.0003, 'batch_size': 16,
          'warmup_steps': 30, 'augment': 'flip_rot90'}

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
        vals = []
        for a in api.QUESTIONS[question]:
            try:
                reply = api.ask_probabilities(self.ask[key(question, a)], image, options=DIGITS + ["-"],
                                              max_tokens=1)
            except Exception:
                reply = None
            vals.append(expected_level(reply))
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
