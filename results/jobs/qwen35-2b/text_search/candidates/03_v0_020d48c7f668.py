"""Ten short calls per galaxy, one per question, each read through the probabilities of the answer token. The
answers of a question are listed as letters A, B, C...; X means the question was not asked. The values of a
question are the model's probabilities of its answer letters (the X letter left out), divided by their sum and
clipped.

Training target: the letter of one volunteer's answer, drawn from the galaxy's vote fractions by a fixed
hash of those fractions and the question (plain arithmetic, no randomness module, the same text on every
call). Across many galaxies, cross-entropy on such draws is minimised when the letter probabilities equal the
vote fractions. A hard majority-answer target would push them towards 0 and 1 instead. Small images and
single-token replies keep the ten calls fast to train and to score."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Per-question letter-probability readout; LoRA trained on a hash-drawn volunteer's answer so token probabilities learn vote fractions."

CONFIG = {'image_size': 320, 'batch_size': 16, 'lr': 0.0003, 'augment': 'flip_rot90'}

NOT_ASKED = "X"
MARK = re.compile(r"\[question: ([a-z0-9-]+)\]")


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
        found = {}
        for q in api.QUESTIONS:
            opts = letters(q)
            probs = api.ask_probabilities(self.ask[q], image, opts + [NOT_ASKED], max_tokens=2)
            if not isinstance(probs, dict):
                probs = {}
            found[q] = [number(probs.get(L)) for L in opts]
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
    so the same arguments always give the same letter. When nobody was asked the question (its fractions are
    None or sum to 0), or the request names no question, the target is "X"."""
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
