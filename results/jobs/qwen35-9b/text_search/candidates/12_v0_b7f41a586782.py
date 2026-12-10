"""One call per question asking which option ONE volunteer chose, read from the option-letter probabilities,
the best file's idea. What changes is how fast the adapter learns.

The best file's request is about 150 text tokens: a sentence, a gloss and an "asked only of" clause, next to 169
image tokens. Training throughput is set by tokens per step, and only one target token per pair is learned. This
file cuts the request to the question id and its lettered options, about 40 text tokens. A step can then hold 6
pairs instead of 5 for about the same tokens, and each step is cheaper. The adapter also moves faster: rank 32,
lr 2e-4, warmup 10. The resolution stays near native (416 px) with vision LoRA, which beat 256 px on a frozen
encoder.

Training targets. As before, the letter of one volunteer's answer: the answer at a fixed hashed position of the
question's cumulative shares, a proper scoring rule for the shares. The stand-in answers with that letter, so
training walks one volunteer's path.

Scoring. Each reached question is one call with max_tokens=1. Every option with a probability above zero opens its
follow-ups. A question's values are its option probabilities divided by their sum and clipped. An option without
a probability stays without a value.
"""

import re
import string

import dspy

from search import program_api as api

IDEA = "Best one-volunteer letter-probability readout with a minimal request (id + options only), batch 6, rank 32, lr 2e-4, 416px vision LoRA: more pairs per second and faster learning."

CONFIG = {
    "image_size": 416,
    "train_vision": True,
    "lora_rank": 32,
    "lora_layers": "all",
    "lr": 2e-4,
    "batch_size": 6,
    "grad_accum": 1,
    "grad_checkpoint": True,
    "augment": "flip_rot90",
    "warmup_steps": 10,
}

LETTERS = string.ascii_uppercase
QUESTION_IDS = tuple(api.QUESTIONS)
QID = re.compile(r"Question id: ([A-Za-z0-9_-]+)")


def instructions(question):
    answers = api.QUESTIONS[question]
    options = " ".join(LETTERS[i] + "=" + a for i, a in enumerate(answers))
    return ("Galaxy Zoo. Question id: " + question + ". Options: " + options
            + ". Letter one volunteer chose:")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        options = [LETTERS[i] for i in range(len(api.QUESTIONS[question]))]
        try:
            probs = api.ask_probabilities(self.ask[question], image, options, max_tokens=1)
        except Exception:
            probs = None
        if not isinstance(probs, dict):
            return [api.NO_VALUE] * len(options)
        vals = []
        for o in options:
            p = probs.get(o)
            try:
                vals.append(api.NO_VALUE if p is None else float(p))
            except Exception:
                vals.append(api.NO_VALUE)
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
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def question_of(request_text):
    m = QID.search(request_text or "")
    if m and m.group(1) in api.QUESTIONS:
        return m.group(1)
    return None


def shares_of(question, fractions):
    vals = list(fractions[api.question_slice(question)])
    if any(v is None for v in vals):
        return None
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    if total <= 0:
        return None
    return [v / total for v in vals]


def position(question, fractions):
    """A fixed position in [0, 1) from the galaxy's fractions and the question (a deterministic hash)."""
    x = 0.0
    for j, v in enumerate(fractions):
        if v is not None:
            x += float(v) * (j + 1.6180339887)
    x += (QUESTION_IDS.index(question) + 1) * 0.7548776662
    return (x * 7919.0) % 1.0


def target_reply(request_text, fractions):
    """Every request asks about one question, named in the request text ("Question id: <question>"). The target
    is one capital letter: the letter (A, B, C ... in the order of api.QUESTIONS[question]) of the answer whose
    interval of the cumulative vote shares (each share clipped to [0, 1] and divided by the question's sum,
    answers with zero share skipped) holds the position u. u = frac(7919 * (sum over the galaxy's known
    fractions f_j of f_j * (j + 1.618...) + (question index + 1) * 0.7548...)), a fixed arithmetic function of
    the arguments with no randomness, so the same arguments always give the same letter. When the question
    cannot be read from the request, or nobody was asked it for this galaxy (its fractions are None) or its
    shares sum to 0, the target is "A"."""
    question = question_of(request_text)
    if question is None:
        return LETTERS[0]
    shares = shares_of(question, fractions)
    if shares is None:
        return LETTERS[0]
    u = position(question, fractions)
    cum, pick = 0.0, None
    for i, s in enumerate(shares):
        if s <= 0:
            continue
        cum += s
        pick = i
        if u < cum:
            break
    return LETTERS[pick if pick is not None else 0]
