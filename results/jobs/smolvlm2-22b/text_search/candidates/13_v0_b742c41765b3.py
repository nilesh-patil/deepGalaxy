"""Thirty short calls per galaxy, one per answer. Each call is read as the expected value of the first written
digit over the digit-token probabilities, on a stated scale where 0 means none of the volunteers asked and 9 means
all of them. The questions are walked along the tree. This is the readout of the best candidate so far.

Three changes aim at the labels the 20 minutes of training see.

(1) Unbiased targets. The earlier target, round(9 x share), is a biased label. A share of 0.03 always becomes 0,
so the model learns 0 where volunteers gave about 3%. Here the target is the share dithered to a digit: floor(9 x
share), plus 1 when a fixed number u in [0, 1) falls below the remainder. u is computed from the galaxy's own vote
fractions and the answer's index. Across galaxies the expected digit / 9 then equals the share. The expected-value
readout estimates exactly the conditional mean that RMSE rewards.

(2) Early stop inside a question. The first answer of a question is asked first. When it gives no digit
probability (under the training stand-in, a question nobody was asked has target "-"), the other answers of that
question and its subtree are skipped. Unasked questions then cost one training pair instead of k. The trained
model always gives the digits some probability, so at scoring all 30 calls are made.

(3) A minimal request text (question, answers, the answer asked about, the scale). This shortens each pair's
prefill, so more pairs fit in the training clock.

A question's values are divided by their sum and clipped. A place where no digit had any probability stays
without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("Best readout (30 expected digits, tree walk) with unbiased dithered digit targets (E[digit]/9 = share), "
        "minimal prompt and early stop inside unasked questions; 384 px, batch 16.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lora_rank': 16, 'lr': 0.0003, 'batch_size': 16,
          'warmup_steps': 30, 'augment': 'flip_rot90'}

DIGITS = [str(d) for d in range(10)]


def marker(question, answer):
    return "[q=" + question + " a=" + answer + "]"


def instruction(question, answer):
    return ("Galaxy Zoo " + question + ": " + ", ".join(api.QUESTIONS[question]) + ". Share of those asked who "
            "chose " + answer + ": one digit, 0 none to 9 all; - if not asked.\n" + marker(question, answer))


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


def unit(fractions, salt):
    """A fixed number in [0, 1) computed from the galaxy's vote fractions (rounded to 1/1000) and a salt."""
    acc = 7 + 31 * salt
    for i, v in enumerate(fractions):
        n = -1 if v is None else int(round(1000 * min(1.0, max(0.0, float(v)))))
        acc = (acc * 1000003 + n + 2 + i) % 2147483647
    acc = (acc * 48271 + salt) % 2147483647
    return acc / 2147483647.0


def target_reply(request_text, fractions):
    """Each request names one (question, answer) by its marker "[q=<q> a=<a>]" in request_text. With s the
    volunteers' share of that answer (0 = none of those asked, 1 = all), the target is one digit: floor(9 x s),
    plus 1 when u < 9 x s - floor(9 x s), capped at 9. Here u is a fixed number in [0, 1) computed from the
    galaxy's vote fractions and the answer's index in api.ANSWERS, so the expected digit / 9 is s. When nobody
    was asked the question (its fractions are None), or the request names no answer, the target is "-"."""
    text = str(request_text or "")
    for idx, (q, a) in enumerate(api.ANSWERS):
        if marker(q, a) in text:
            s = shares(q, fractions)
            if s is None:
                return "-"
            x = 9.0 * s[api.QUESTIONS[q].index(a)]
            lo = int(math.floor(x))
            d = lo + (1 if unit(fractions, idx) < x - lo else 0)
            return str(min(9, max(0, d)))
    return "-"
