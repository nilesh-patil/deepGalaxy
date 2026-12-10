"""Up to thirty short calls per galaxy, read through the probabilities of the answer letter. Each request states
the question in Galaxy Zoo's plain wording. The answers are listed as letters A, B, C...; X means the question
was not asked.

Volunteer 1 is asked every question. Volunteers 2 and 3 are asked a question only when volunteer 1's most
probable letter is not X. While the training pairs are built, the stand-in model puts all weight on the target
letter, so a question nobody was asked gives one "X" pair instead of three. Training is compute bound (about
15k pairs seen of ~390k made), so a larger share of the pairs seen are informative answers rather than "X". At
scoring time a question that volunteer 1 reads as not asked keeps volunteer 1's letter values alone. Those
questions are mostly unscored anyway.

The values of one call are the probabilities of its answer letters (X left out), divided by their sum. The calls
of a question are averaged place by place (plain mean over the calls made), divided by their sum again and
clipped. Training target: the letter of volunteer i's answer, drawn from the vote shares with the stratified
uniform number u_i = (h + i - 1) / 3, h a fixed hash of the question and the 30 fractions."""

import re
import string

import dspy

from search import program_api as api

IDEA = "3-volunteer plain-English letter readout; volunteers 2-3 asked only where volunteer 1 does not pick X, so training sees fewer wasted 'X' pairs."

CONFIG = {'image_size': 320, 'batch_size': 16, 'lr': 0.0003, 'lora_rank': 16, 'augment': 'flip_rot90',
          'warmup_steps': 30}

N_DRAWS = 3
NOT_ASKED = "X"
MARK = re.compile(r"\[question: ([^\]]+)\] \[volunteer: (\d+)\]")

QUESTION_TEXT = {
    'smooth-or-featured': "Is the galaxy simply smooth and rounded, with no sign of a disk?",
    'disk-edge-on': "Could this be a disk viewed edge-on?",
    'has-spiral-arms': "Is there any sign of a spiral arm pattern?",
    'bar': "Is there a sign of a bar feature through the centre of the galaxy?",
    'bulge-size': "How prominent is the central bulge, compared with the rest of the galaxy?",
    'something-odd': "Is there anything odd about the galaxy (a ring, lens, disturbance, merger, dust lane)?",
    'how-rounded': "How rounded is the smooth galaxy?",
    'bulge-shape': "Does the edge-on galaxy have a bulge at its centre? If so, what shape?",
    'edge-on-bulge': "Does the edge-on galaxy have a bulge at its centre? If so, what shape?",
    'spiral-winding': "How tightly wound do the spiral arms appear?",
    'spiral-arm-count': "How many spiral arms are there?",
    'merging': "Is the galaxy merging or disturbed?",
}

ANSWER_TEXT = {
    'smooth': "smooth (no features, no disk)",
    'featured-or-disk': "features or disk",
    'artifact': "star, artifact or bad image",
    'round': "completely round / rounded",
    'in-between': "in between round and cigar",
    'cigar-shaped': "cigar-shaped, very elongated",
    'cigar': "cigar-shaped, very elongated",
    'boxy': "boxy bulge",
    'no-bulge': "no bulge",
    'no': "no",
    'yes': "yes",
    'just-noticeable': "just noticeable bulge",
    'obvious': "obvious bulge",
    'dominant': "dominant bulge",
    'tight': "tightly wound",
    'medium': "medium winding",
    'loose': "loosely wound",
    'more-than-4': "more than four",
    'cant-tell': "can't tell",
}


def letters(question):
    return list(string.ascii_uppercase[:len(api.QUESTIONS[question])])


def question_text(question):
    return QUESTION_TEXT.get(question, question.replace("-", " ") + "?")


def answer_text(answer):
    return ANSWER_TEXT.get(answer, answer.replace("-", " "))


def instructions(question, i):
    opts = "\n".join(L + ": " + answer_text(a) for L, a in zip(letters(question), api.QUESTIONS[question]))
    return ("This is an SDSS galaxy image from Galaxy Zoo. [question: " + question + "] [volunteer: " + str(i)
            + "] Volunteers were asked: \"" + question_text(question) + "\" Give the answer that volunteer number "
            + str(i) + ", picked at random, gave. Options:\n" + opts + "\n" + NOT_ASKED
            + ": no volunteer's earlier answers led to this question\nReply with the letter only.")


def number(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def x_wins(probs, opts):
    """True when the X letter is strictly more probable than every answer letter (control flow only)."""
    px = number(probs.get(NOT_ASKED))
    if px is None:
        return False
    for L in opts:
        p = number(probs.get(L))
        if p is not None and p >= px:
            return False
    return True


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {(q, i): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, i)))
                    for q in api.QUESTIONS for i in range(1, N_DRAWS + 1)}

    def forward(self, image):
        draws, skip = [], set()
        for i in range(1, N_DRAWS + 1):
            found = {}
            for q in api.QUESTIONS:
                if i > 1 and q in skip:
                    continue
                opts = letters(q)
                probs = api.ask_probabilities(self.ask[(q, i)], image, opts + [NOT_ASKED], max_tokens=2)
                if not isinstance(probs, dict):
                    probs = {}
                if i == 1 and x_wins(probs, opts):
                    skip.add(q)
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
