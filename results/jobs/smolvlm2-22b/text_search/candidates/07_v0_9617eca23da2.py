"""Thirty short calls per galaxy, one per answer. Each is read as the expected value of the first written digit (0 =
none of the volunteers asked, 9 = all of them) over the digit-token probabilities. This is the readout that beat
the constant so far.

The bet here is on what the model sees, not on how it answers. The earlier per-answer run trained only the
language side, on a frozen vision encoder made for natural images. Here LoRA also adapts the vision tower (rank
32), with free-angle rotations, since a galaxy's votes do not depend on its orientation. Each request also
states its question in plain words (what the volunteers were actually shown), not only as a slug. That helps the
model ground the question from the first training step.

A question's values are divided by their sum and clipped. A place where no digit had any probability stays
without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("30 per-answer expected-digit calls (0-9 over digit-token probabilities) with the vision tower trained "
        "(LoRA rank 32), free rotations, and each question stated in Galaxy Zoo's words; 384 px.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lora_rank': 32, 'lr': 0.0002, 'train_vision': True,
          'batch_size': 8, 'grad_accum': 2, 'augment': 'flip_rot', 'warmup_steps': 30}

DIGITS = [str(d) for d in range(10)]

WORDING = {
    'smooth-or-featured': "Is the galaxy simply smooth and rounded, does it show features or a disk, or is it a "
                          "star or artifact?",
    'disk-edge-on': "Could this be a disk viewed edge-on?",
    'has-spiral-arms': "Is there any sign of a spiral arm pattern?",
    'bar': "Is there a bar feature through the centre of the galaxy?",
    'bulge-size': "How prominent is the central bulge, compared with the rest of the galaxy?",
    'something-odd': "Is there anything odd about the galaxy?",
    'how-rounded': "How rounded is the smooth galaxy: completely round, in between, or cigar-shaped?",
    'bulge-shape': "Does the edge-on galaxy have a bulge at its centre, and if so what shape?",
    'spiral-winding': "How tightly wound do the spiral arms appear?",
    'spiral-arm-count': "How many spiral arms are there?",
}


def marker(question, answer):
    return "[question=" + question + " answer=" + answer + "]"


def instruction(question, answer):
    answers = ", ".join(api.QUESTIONS[question])
    words = WORDING.get(question, "")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers who reached the "
            "question '" + question + "' (" + words + ") chose one of: " + answers + ". On a scale from 0 (none "
            "of them) to 9 (all of them), how many chose '" + answer + "'? Reply with a single digit from 0 to 9, "
            "or - if nobody would have been asked this question.\n" + marker(question, answer))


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
