"""Forty short calls per galaxy: four per question, each read through the probabilities of the answer letter.
The answers of a question are listed as letters A, B, C...; X means the question was not asked. Each of the
four calls names a different volunteer ("[volunteer: 1]" ... "[volunteer: 4]"). The values of one call are the
probabilities of its answer letters (X left out), divided by their sum. The four calls of a question are
averaged place by place (plain mean), divided by their sum again and clipped.

The best program so far used three stratified volunteers. This one uses four. Volunteer i's target is drawn
with the uniform number u_i = (h + i - 1) / 4, so each volunteer covers one quarter of the vote distribution,
and its target letter is nearly determined by the shares (low target noise). The mean of the four readouts
aims at the vote fractions. Training is compute bound: far fewer pairs are seen than are made. So the image
is cut to 256 px (fewer image tokens) and the prompt to a minimum, and the batch is larger. Then more galaxies
are seen in the 1200 s, and the extra calls stay affordable at scoring time."""

import re
import string

import dspy

from search import program_api as api

IDEA = "4 stratified volunteers per question (letter-probability readout, plain mean); 256 px, minimal prompts, batch 32 for more galaxies per clock."

CONFIG = {'image_size': 256, 'batch_size': 32, 'lr': 0.0004, 'lora_rank': 16, 'augment': 'flip_rot90',
          'warmup_steps': 30}

N_DRAWS = 4
NOT_ASKED = "X"
MARK = re.compile(r"\[question: ([^\]]+)\] \[volunteer: (\d+)\]")


def letters(question):
    return list(string.ascii_uppercase[:len(api.QUESTIONS[question])])


def instructions(question, i):
    opts = " ".join(L + "=" + a for L, a in zip(letters(question), api.QUESTIONS[question]))
    return ("Galaxy Zoo image. [question: " + question + "] [volunteer: " + str(i) + "] Answer of volunteer "
            + str(i) + ": " + opts + " " + NOT_ASKED + "=not asked. Letter only.")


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
    [0, 1], divided by their sum) by the uniform number u = (h + i - 1) / 4. Here h is a fixed hash of the question
    name and the 30 fractions, so the four volunteers' draws are stratified and the same arguments always give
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
