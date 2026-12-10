"""Thirty short calls per galaxy: three per question (groups 1-3), each read through the probabilities of the
first answer letter. Each request states the question the way Galaxy Zoo volunteers saw it. The answers are
listed as letters A, B, C...; X means the question was not asked. The values of one call are the probabilities
of its answer letters (X left out), divided by their sum. The three calls of a question are averaged place by
place (plain mean), divided by their sum again and clipped.

What changes is the training target. Training is compute bound: about one image pass per training pair. A
one-letter target carries a single noisy draw from the vote shares. Here the reply lists the answers of four
volunteers, "B A A C". The four letters are stratified draws u_j = (h + j) / 4, j = 0..3, with h a fixed hash of
the question and the 30 fractions, so together they cover the vote shares evenly. The list is rotated to start
at stratum r, where r is a second hash that depends on the group number. Over galaxies, the first letter then
starts at a uniformly random stratum, so its distribution is exactly the vote shares and its probability is
still the right readout. The next three letters add three more draws of supervision from the same image pass,
at the cost of a few extra target tokens."""

import re
import string

import dspy

from search import program_api as api

IDEA = "3 plain-English prompts per question, letter-probability readout; target lists 4 stratified volunteers' letters (rotated by hash) for more signal per image pass."

CONFIG = {'image_size': 320, 'batch_size': 16, 'lr': 0.0003, 'lora_rank': 16, 'augment': 'flip_rot90',
          'warmup_steps': 30}

N_GROUPS = 3
N_LISTED = 4
NOT_ASKED = "X"
MARK = re.compile(r"\[question: ([^\]]+)\] \[group: (\d+)\]")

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
    return ("This is an SDSS galaxy image from Galaxy Zoo. [question: " + question + "] [group: " + str(i)
            + "] Volunteers were asked: \"" + question_text(question) + "\" Four volunteers of group " + str(i)
            + ", picked at random, each gave one answer. Options:\n" + opts + "\n" + NOT_ASKED
            + ": no volunteer's earlier answers led to this question\nReply with their four letters separated by "
            "spaces, or " + NOT_ASKED + " alone.")


def number(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {(q, i): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, i)))
                    for q in api.QUESTIONS for i in range(1, N_GROUPS + 1)}

    def forward(self, image):
        draws = []
        for i in range(1, N_GROUPS + 1):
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


def pick(opts, values, u):
    cum = 0.0
    for L, v in zip(opts, values):
        cum += v
        if u < cum:
            return L
    for L, v in zip(reversed(opts), reversed(values)):
        if v > 0:
            return L
    return opts[0]


def target_reply(request_text, fractions):
    """Every request asks one question for one group of volunteers (named as "[question: <name>] [group: i]").
    When the question was asked for this galaxy, the target is four answer letters separated by single spaces.
    Letter j (j = 0..3) is the answer picked from the volunteers' shares (the question's fractions clipped to
    [0, 1], divided by their sum) by the stratified uniform number (h + j) / 4. Here h is a fixed hash of the
    question name and the 30 fractions. The four letters are then rotated to start at position r =
    floor(4 * g), where g is a fixed hash of the same key and the group number. The same arguments always give
    the same text, and the first letter is distributed as the vote shares. When nobody was asked the question
    (its fractions are None or sum to 0), or the request names no known question, the target is the single
    letter "X"."""
    m = MARK.search(request_text or "")
    if not m or m.group(1) not in api.QUESTIONS:
        return NOT_ASKED
    q = m.group(1)
    i = min(max(int(m.group(2)), 1), N_GROUPS)
    values = fractions[api.question_slice(q)]
    if any(v is None for v in values):
        return NOT_ASKED
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    if total <= 0:
        return NOT_ASKED
    key = q + "|" + ",".join("n" if v is None else "%.5f" % v for v in fractions)
    h = unit_hash(key)
    opts = letters(q)
    drawn = [pick(opts, values, (h + j) / N_LISTED * total) for j in range(N_LISTED)]
    r = int(unit_hash(key + "|group " + str(i)) * N_LISTED) % N_LISTED
    return " ".join(drawn[r:] + drawn[:r])
