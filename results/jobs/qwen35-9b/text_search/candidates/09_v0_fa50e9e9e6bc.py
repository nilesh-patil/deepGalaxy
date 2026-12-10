"""Each call asks for one answer's vote share, written as a single letter, and is read from the probabilities of
those letters.

Why. The best files so far train on one volunteer's answer per question: one Bernoulli draw per training pair, a
very noisy label. Here every training pair carries the answer's actual share. The share is written as one of 11
letters, A=0 tenths ... K=10 tenths. The rounding is dithered by a fixed arithmetic hash, so the letter's
expected value equals the exact share. After cross-entropy training, the expected value over the 11 letter
probabilities estimates the share itself. That is the mean RMSE rewards, not a greedy mode.

Requests. There is one request per answer: 30 predictors, each naming its answer as "Answer id: <question>/<answer>".
The program walks the question tree. For each reached question it asks every answer. An answer whose expected
share is above zero, or has no value, opens its follow-ups. A question's values are divided by their sum and
clipped. A value whose letters had no probability stays without one.

Calls. Up to 30 one-token prefill calls per galaxy on short requests at 256 px (64 image tokens). That is about
3x the 3,000 calls that took 260 s at 256 px with longer requests, so it should still fit the scoring clock.

Config. 256 px with vision LoRA, batch 10 with gradient checkpointing: about 1,400 tokens per step, below the
sizes known to fit.
"""

import math
import re
import string

import dspy

from search import program_api as api

IDEA = "One call per answer asking its share in tenths as one letter (A=0..K=10), trained on hash-dithered (unbiased) tenths, read as the expected value over the 11 letter probabilities."

CONFIG = {
    "image_size": 256,
    "train_vision": True,
    "lora_rank": 16,
    "lora_layers": "all",
    "lr": 1.5e-4,
    "batch_size": 10,
    "grad_accum": 1,
    "grad_checkpoint": True,
    "augment": "flip_rot90",
    "warmup_steps": 20,
}

LETTERS = string.ascii_uppercase
LEVELS = 10
CODES = tuple(LETTERS[i] for i in range(LEVELS + 1))
SCALE = ", ".join(LETTERS[i] + "=" + str(i) for i in range(LEVELS + 1))
AID = re.compile(r"Answer id: ([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)")


def key(question, answer):
    return question + "/" + answer


def instructions(question, answer):
    return ("SDSS galaxy image. Answer id: " + key(question, answer) + ".\n"
            "Galaxy Zoo volunteers were asked '" + question.replace("-", " ") + "' with the answers "
            + ", ".join(api.QUESTIONS[question]) + ". What share of them chose '" + answer + "'? "
            "Reply with one letter only, the share in tenths (" + SCALE + ").")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a)))
                    for q in api.QUESTIONS for a in api.QUESTIONS[q]}

    def share(self, question, answer, image):
        """Expected value of the share over the probabilities of the 11 letters (letter i means i tenths)."""
        try:
            probs = api.ask_probabilities(self.ask[key(question, answer)], image, list(CODES), max_tokens=1)
        except Exception:
            return api.NO_VALUE
        if not isinstance(probs, dict):
            return api.NO_VALUE
        total, acc = 0.0, 0.0
        for level, code in enumerate(CODES):
            p = probs.get(code)
            if p is None:
                continue
            try:
                p = float(p)
            except Exception:
                continue
            if not p >= 0:
                continue
            total += p
            acc += p * level / LEVELS
        return acc / total if total > 0 else api.NO_VALUE

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = [self.share(q, a, image) for a in api.QUESTIONS[q]]
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def shares_of(question, fractions):
    vals = list(fractions[api.question_slice(question)])
    if any(v is None for v in vals):
        return None
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    if total <= 0:
        return None
    return [v / total for v in vals]


def position(fractions, salt):
    """A fixed position in [0, 1) from the galaxy's fractions and a salt (a deterministic arithmetic hash)."""
    x = 0.0
    for j, v in enumerate(fractions):
        if v is not None:
            x += float(v) * (j + 1.6180339887)
    x += salt * 0.7548776662
    return (x * 7919.0) % 1.0


def target_reply(request_text, fractions):
    """Every request asks about one answer, named in the request text as "Answer id: <question>/<answer>". The
    target is one capital letter giving that answer's share of its question's volunteers in tenths: A=0, B=1, ...,
    K=10. The share is clipped to [0, 1] and divided by the question's sum. With x = 10 * share, the letter is
    floor(x) + 1 when u < x - floor(x), and floor(x) otherwise. Here u = frac(7919 * (sum over the galaxy's known
    fractions f_j of f_j * (j + 1.618...) + (index of the answer in api.ANSWERS + 1) * 0.7548...)), a fixed
    arithmetic function of the arguments with no randomness, so the same arguments always give the same letter and
    the letter's average equals the share. When nobody was asked the question for this galaxy (its fractions are
    None) or its shares sum to 0, the letter is that of an equal share 1/k rounded to the nearest tenth (k the
    number of answers). When the answer cannot be read from the request, the target is "A"."""
    m = AID.search(request_text or "")
    if not m or m.group(1) not in api.QUESTIONS or m.group(2) not in api.QUESTIONS[m.group(1)]:
        return CODES[0]
    q, a = m.group(1), m.group(2)
    answers = api.QUESTIONS[q]
    shares = shares_of(q, fractions)
    if shares is None:
        return CODES[int(math.floor(LEVELS / len(answers) + 0.5))]
    x = LEVELS * shares[answers.index(a)]
    low = int(math.floor(x))
    if low >= LEVELS:
        return CODES[LEVELS]
    u = position(fractions, api.ANSWERS.index((q, a)) + 1)
    return CODES[low + (1 if u < x - low else 0)]
