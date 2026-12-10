"""Thirty short calls per galaxy, one per answer. Each asks what share of the volunteers chose that answer and
offers eleven letters, A = 0%, B = 10%, ..., K = 100% (the letter at position j stands for 10*j percent, as the
request says), plus X for a question nobody was asked. The value of an answer is the expected value over the
probabilities of the eleven bin letters: their probabilities, divided by their sum, times the percentage each
letter names, turned into a fraction. A question's values are then divided by their sum and clipped.

Training target: the bin letter of the volunteers' share s of that answer, dithered by a fixed hash: bin =
floor(10*s + u), with u in [0, 1) a hash of the question, the answer and the 30 fractions. On average the
dithered bin equals 10*s exactly, so the expected value over the learned bin probabilities aims at the true
share rather than a rounded one. A question nobody was asked is trained to "X"."""

import math
import re
import string

import dspy

from search import program_api as api

IDEA = "One call per answer choosing a 10%-bin letter (A=0%..K=100%); expected value over bin-letter probabilities; hash-dithered bin targets."

CONFIG = {'image_size': 320, 'batch_size': 16, 'lr': 0.0003, 'augment': 'flip_rot90', 'warmup_steps': 30}

BINS = list(string.ascii_uppercase[:11])
NOT_ASKED = "X"
MARK = re.compile(r"\[question: ([^\]]+)\] \[answer: ([^\]]+)\]")


def instructions(question, answer):
    answers = ", ".join(api.QUESTIONS[question])
    scale = "\n".join(L + ": " + str(10 * j) + "%" for j, L in enumerate(BINS))
    return ("This is an SDSS galaxy image from Galaxy Zoo. [question: " + question + "] [answer: " + answer
            + "] Volunteers were asked '" + question.replace("-", " ") + "' with the answers " + answers
            + ". What share of the volunteers chose '" + answer + "'? Options:\n" + scale + "\n" + NOT_ASKED
            + ": no volunteer's earlier answers led to this question\nReply with the letter only.")


def number(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a)))
                    for q in api.QUESTIONS for a in api.QUESTIONS[q]}

    def forward(self, image):
        found = {}
        for q in api.QUESTIONS:
            vals = []
            for a in api.QUESTIONS[q]:
                probs = api.ask_probabilities(self.ask[(q, a)], image, BINS + [NOT_ASKED], max_tokens=2)
                if not isinstance(probs, dict):
                    probs = {}
                total, weighted = 0.0, 0.0
                for j, L in enumerate(BINS):
                    p = number(probs.get(L))
                    if p is None:
                        continue
                    total += p
                    weighted += p * (10 * j)
                vals.append(weighted / total / 100.0 if total > 0 else api.NO_VALUE)
            found[q] = vals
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
    """Every request asks about one answer of one question (named as "[question: <q>] [answer: <a>]") and
    wants a single letter; the target is that letter. When the question was asked for this galaxy, the letter is
    the bin floor(10*s + u), capped at 10, of the alphabet A..K (A = 0%, K = 100%). Here s is that answer's share
    (the question's fractions clipped to [0, 1] and divided by their sum), and u in [0, 1) is a fixed hash of the
    question, the answer and the 30 fractions, so the same arguments always give the same letter. When nobody
    was asked the question (its fractions are None or sum to 0), or the request names no known question and
    answer, the target is "X"."""
    m = MARK.search(request_text or "")
    if not m or m.group(1) not in api.QUESTIONS or m.group(2) not in api.QUESTIONS[m.group(1)]:
        return NOT_ASKED
    q, a = m.group(1), m.group(2)
    values = fractions[api.question_slice(q)]
    if any(v is None for v in values):
        return NOT_ASKED
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    if total <= 0:
        return NOT_ASKED
    s = values[list(api.QUESTIONS[q]).index(a)] / total
    key = q + "/" + a + "|" + ",".join("n" if v is None else "%.5f" % v for v in fractions)
    j = int(math.floor(10.0 * s + unit_hash(key)))
    j = min(max(j, 0), len(BINS) - 1)
    return BINS[j]
