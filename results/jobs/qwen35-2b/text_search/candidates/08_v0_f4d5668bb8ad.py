"""One short call per question reached in the question tree, each read through the probabilities of the
answer letter (A, B, C...; X means the question was not asked). The walk starts at the first question. A
follow-up is asked wherever an answer leading to it was not ruled out: its probability is missing or above
zero. While scoring, letter probabilities are practically never exactly zero, so nearly every question is
asked. While building training pairs, the stand-in model puts all weight on its target letter, so the walk
follows exactly one simulated volunteer's path through the tree. Almost every training pair is then an
informative answer instead of an "X", and the 1200 s of training clock covers about three times as many
galaxies. The values of a question are its letter probabilities (X left out), divided by their sum and
clipped; a question the walk did not reach stays without values.

Training target: the letter of one volunteer's answer, drawn from the vote shares by a fixed hash of the
question and the galaxy's fractions (an independent draw per question), so the letter probabilities learn the
vote fractions."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Tree walk with letter-probability readout; training follows one hash-drawn volunteer path so pairs are informative, not 'X'; 384 px."

CONFIG = {'image_size': 384, 'batch_size': 16, 'lr': 0.0003, 'lora_rank': 32, 'augment': 'flip_rot90',
          'warmup_steps': 30}

NOT_ASKED = "X"
MARK = re.compile(r"\[question: ([^\]]+)\]")


def letters(question):
    return list(string.ascii_uppercase[:len(api.QUESTIONS[question])])


def instructions(question):
    opts = "\n".join(L + ": " + a for L, a in zip(letters(question), api.QUESTIONS[question]))
    return ("This is an SDSS galaxy image from Galaxy Zoo. [question: " + question + "] Volunteers were asked '"
            + question.replace("-", " ") + "'. Give the answer that one randomly chosen volunteer gave. Options:\n"
            + opts + "\n" + NOT_ASKED + ": no volunteer's earlier answers led to this question\n"
            "Reply with the letter only.")


def number(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked or q not in api.QUESTIONS:
                continue
            asked.add(q)
            opts = letters(q)
            probs = api.ask_probabilities(self.ask[q], image, opts + [NOT_ASKED], max_tokens=2)
            if not isinstance(probs, dict):
                probs = {}
            vals = [number(probs.get(L)) for L in opts]
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:   # follow every answer the reply did not rule out
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def unit_hash(text):
    """A fixed number in [0, 1) from a text (FNV-1a with a final mix): the same text always gives the same number."""
    h = 2166136261
    for ch in text:
        h = ((h ^ ord(ch)) * 16777619) % 4294967296
    h ^= h >> 16
    h = (h * 73244475) % 4294967296
    h ^= h >> 16
    return h / 4294967296


def target_reply(request_text, fractions):
    """Every request asks one question (named in the request as "[question: <name>]") for a single answer letter.
    The target is that one letter. When the question was asked for this galaxy, it is the letter of the answer
    picked by one draw from the volunteers' shares (the question's fractions clipped to [0, 1] and divided by
    their sum). The draw's uniform number is a fixed hash of the question name and the galaxy's 30 fractions,
    so the same arguments always give the same letter and each question's draw is independent of the others.
    When nobody was asked the question (its fractions are None or sum to 0), or the request names no question,
    the target is "X"."""
    m = MARK.search(request_text or "")
    if not m or m.group(1) not in api.QUESTIONS:
        return NOT_ASKED
    q = m.group(1)
    values = fractions[api.question_slice(q)]
    if any(v is None for v in values):
        return NOT_ASKED
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    if total <= 0:
        return NOT_ASKED
    key = q + "|" + ",".join("n" if v is None else "%.5f" % v for v in fractions)
    u = unit_hash(key) * total
    cum = 0.0
    opts = letters(q)
    for L, v in zip(opts, values):
        cum += v
        if u < cum:
            return L
    for L, v in zip(reversed(opts), reversed(values)):
        if v > 0:
            return L
    return opts[0]
