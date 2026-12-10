"""Thirty short calls per galaxy: three per question, each read through the probabilities of the answer letter
(A, B, C... for the answers, X for a question nobody was asked). The values of one call are the probabilities of
its answer letters (X left out), divided by their sum. The three calls of a question (volunteers 1-3) are
averaged place by place (plain mean), divided by their sum again and clipped.

The program is the best one so far; only the resolution changes. Images are seen at 416 px, close to the
native 424, instead of 320. The vision tower stays frozen; that setting trained stably, while the vision-tower
run at 448 px collapsed. LoRA on the language side gets rank 32. The follow-up questions (bar, arm count,
winding, bulge size) hinge on detail that 320 px may blur, and this tests whether the extra image tokens are
worth the fewer training steps they leave.

Training target: the letter of volunteer i's answer, drawn from the vote shares with the stratified uniform
number u_i = (h + i - 1) / 3, h a fixed hash of the question and the 30 fractions."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Best 3-stratified-volunteer letter-probability program at near-native 416 px, frozen vision tower, language LoRA rank 32."

CONFIG = {'image_size': 416, 'train_vision': False, 'lora_rank': 32, 'lora_layers': 'all', 'lr': 0.0003,
          'batch_size': 16, 'grad_accum': 1, 'augment': 'flip_rot90', 'warmup_steps': 30, 'weight_decay': 0.0}

N_DRAWS = 3
NOT_ASKED = "X"
MARK = re.compile(r"\[question: ([^\]]+)\] \[volunteer: (\d+)\]")


def letters(question):
    return list(string.ascii_uppercase[:len(api.QUESTIONS[question])])


def instructions(question, i):
    opts = "\n".join(L + ": " + a for L, a in zip(letters(question), api.QUESTIONS[question]))
    return ("SDSS galaxy image from Galaxy Zoo. [question: " + question + "] [volunteer: " + str(i)
            + "] Volunteers were asked '" + question.replace("-", " ") + "'. Give the answer volunteer " + str(i)
            + ", picked at random, gave. Options:\n" + opts + "\n" + NOT_ASKED
            + ": question not asked\nReply with the letter only.")


def number(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {(q, i): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, i)))
                    for q in api.QUESTIONS for i in range(1, N_DRAWS + 1)}

    def forward(self, image):
        draws = []
        for i in range(1, N_DRAWS + 1):
            found = {}
            for q in api.QUESTIONS:
                opts = letters(q)
                probs = api.ask_probabilities(self.ask[(q, i)], image, opts + [NOT_ASKED], max_tokens=2)
                if not isinstance(probs, dict):
                    probs = {}
                found[q] = [number(probs.get(L)) for L in opts]
            draws.append(api.normalise(api.values(found)))
        return api.result(api.clip(api.normalise(api.mean(draws))))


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
    """Every request asks one question for one numbered volunteer (named as "[question: <name>] [volunteer: i]")
    and wants a single answer letter; the target is that letter. When the question was asked for this galaxy,
    the letter is that of the answer picked from the volunteers' shares (the question's fractions clipped to
    [0, 1], divided by their sum) by the uniform number u = (h + i - 1) / 3. Here h is a fixed hash of the question
    name and the 30 fractions, so the three volunteers' draws are stratified and the same arguments always give
    the same letter. When nobody was asked the question (its fractions are None or sum to 0), or the request
    names no question, the target is "X"."""
    m = MARK.search(request_text or "")
    if not m or m.group(1) not in api.QUESTIONS:
        return NOT_ASKED
    q = m.group(1)
    i = min(max(int(m.group(2)), 1), N_DRAWS)
    values = fractions[api.question_slice(q)]
    if any(v is None for v in values):
        return NOT_ASKED
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    if total <= 0:
        return NOT_ASKED
    key = q + "|" + ",".join("n" if v is None else "%.5f" % v for v in fractions)
    u = (unit_hash(key) + (i - 1)) / N_DRAWS * total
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
