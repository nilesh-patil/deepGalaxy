"""Thirty short calls per galaxy, one per answer, read the same way as the best candidate so far: the expected
value of the first written digit (0 = none of the volunteers asked, 9 = all of them) over the digit-token
probabilities.

What changes is the training signal. In the earlier per-answer program, every training pair taught the model one
binned share and nothing else: a full image prefill for a single label. Here the target starts with the same
single digit for the requested answer. It then continues with the whole ten-line digit table of the galaxy, so
each pair carries all 30 labels. A table line is the shares of one question's answers, or "-" when nobody was
asked it. The scorer still reads only the first token (max_tokens=1), so scoring costs the same as before. The
instruction is cut to a short line, which makes both training and scoring prefill shorter, so 20 minutes see
more galaxies.

A question's values are divided by their sum and clipped. A place where no digit had any probability stays
without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("30 per-answer calls read as the expected digit 0-9 (first token only), but each training target also "
        "writes the galaxy's full 30-share digit table (30 labels per pair instead of 1); short prompt; 384 px.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lora_rank': 16, 'lr': 0.0003, 'batch_size': 16,
          'warmup_steps': 30, 'augment': 'flip_rot90'}

DIGITS = [str(d) for d in range(10)]


def marker(question, answer):
    return "[question=" + question + " answer=" + answer + "]"


def instruction(question, answer):
    return ("SDSS galaxy. Galaxy Zoo question '" + question + "' (answers: " + ", ".join(api.QUESTIONS[question])
            + "). First write how many of the volunteers asked chose '" + answer + "': one digit, 0 none to 9 all, "
            "or - if nobody was asked. Then the digit table of all questions.\n" + marker(question, answer))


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


def table(fractions):
    lines = []
    for q in api.QUESTIONS:
        s = shares(q, fractions)
        lines.append("-" if s is None else " ".join(str(int(round(9 * v))) for v in s))
    return "\n".join(lines)


def target_reply(request_text, fractions):
    """Each request names one (question, answer) by its marker "[question=<q> answer=<a>]". The target's first
    line is one character: the digit round(9 x share) of that answer (0 = none of those asked, 9 = all), or "-"
    when nobody was asked the question (its fractions are None). Then come ten lines, one per question in the
    order of api.QUESTIONS: the digits round(9 x share) of that question's answers separated by spaces, or "-"
    for a question nobody was asked. A request naming no answer gets "-" as its first line, then the same ten
    lines."""
    text = str(request_text or "")
    block = table(fractions)
    for q, a in api.ANSWERS:
        if marker(q, a) in text:
            s = shares(q, fractions)
            first = "-" if s is None else str(int(round(9 * s[api.QUESTIONS[q].index(a)])))
            return first + "\n" + block
    return "-\n" + block
