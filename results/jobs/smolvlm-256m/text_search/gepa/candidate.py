"""One call per question, all ten every time. The first token is a split-code letter read through its
probabilities, as in 334a380a78aa. Two things change.

 * Finer codes. m is the largest number of volunteers whose splits fit in the 20 letters, with no cap at 9: 19 for
   the yes/no questions (20 codes), 4 for 3 answers, 3 for 4, 1 for 6. With systematic sampling a target share is
   off by at most 1/m, so for the four yes/no questions the dither noise in each target halves (sd about 0.026
   instead of 0.056). Cross-entropy then gets a sharper signal per pair, and the expected value over the letters
   stays unbiased.
 * A short block. After the letter come ten lines "a C", one per question in Galaxy Zoo order: that question's
   code letter, drawn with an offset independent of the first letter, or '-' if nobody was asked. That is about 20
   extra target tokens instead of the ninths block's 50, so steps stay fast. Each image pass still trains a label
   for every question, and the first letter gets one more independent sample of its own question.

Config: 334a380a78aa's fast LM-only config (rank 128, lr 1e-3, batch 48, exact rot90).

'-' is not a code letter, and the readout divides the code letters' probabilities by their total, so it estimates
the split among galaxies where the question was asked, the only ones scored.

Read-out: per question, sum over code letters of P(letter) * count_i / m, the listed letters' probabilities divided
by their total; each question divided by its sum; clipped. A question whose probabilities could not be read stays
without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("Finer split codes (m = 19 for yes/no questions, all 20 letters) read by letter probabilities, plus a short "
        "block of every question's code letter (independent dither) after the first letter; fast LM-only config.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 512}}, 'lora_rank': 128, 'lr': 0.001, 'batch_size': 48,
          'warmup_steps': 60, 'augment': 'flip_rot90'}

LETTERS = "ABCDEFGHIJKLMNOPQRST"
ORDER = list(api.QUESTIONS)
LABELS = "abcdefghij"


def volunteers(k):
    """The largest m whose splits over k answers fit in the 20 code letters (19 for 2 answers)."""
    m = 1
    while math.comb(m + 1 + k - 1, k - 1) <= len(LETTERS):
        m += 1
    return m


def splits(m, k):
    """All ways to split m volunteers over k answers, first answer's count descending, then the rest likewise."""
    if k == 1:
        return [(m,)]
    out = []
    for first in range(m, -1, -1):
        for rest in splits(m - first, k - 1):
            out.append((first,) + rest)
    return out


M = {q: volunteers(len(api.QUESTIONS[q])) for q in api.QUESTIONS}
CODES = {q: splits(M[q], len(api.QUESTIONS[q])) for q in api.QUESTIONS}


def letters_of(question):
    return [LETTERS[i] for i in range(len(CODES[question]))]


def instructions(question):
    return ("Question: " + question + "\nAnswers: " + ", ".join(api.QUESTIONS[question]) + "\n"
            "First one letter: how " + str(M[question]) + " Galaxy Zoo volunteers split over these answers for this "
            "galaxy. Letters A, B, ... list the splits by count per answer, first answer's count from high to low, "
            "then the next. '-' if not asked. Then ten lines a-j, one per question in Galaxy Zoo order: the line's "
            "letter, a space, and that question's split letter by the same rule, or '-' if not asked.")


def token_probs(reply, options):
    """Probabilities of the option tokens in what api.ask_probabilities returned (keys stripped; log probabilities
    turned into probabilities; a token listed twice summed)."""
    pairs = []

    def numeric(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def scan(obj, depth):
        if isinstance(obj, dict):
            if "token" in obj:
                name = str(obj.get("token")).strip()
                for field in ("logprob", "prob", "probability"):
                    if name in options and numeric(obj.get(field)):
                        pairs.append((name, float(obj.get(field))))
                        return True
            here = [(str(k).strip(), float(v)) for k, v in obj.items() if str(k).strip() in options and numeric(v)]
            if here:
                pairs.extend(here)
                return True
            if depth < 3:
                for v in obj.values():
                    if scan(v, depth + 1):
                        return True
        elif isinstance(obj, (list, tuple)) and depth < 3:
            found = False
            for v in obj:
                found = scan(v, depth + 1) or found
            return found
        return False

    scan(reply, 0)
    if not pairs:
        return {}
    as_log = all(v <= 0 for _, v in pairs)
    out = {}
    for name, v in pairs:
        out[name] = out.get(name, 0.0) + (math.exp(v) if as_log else v)
    return out


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def question_values(self, question, image):
        k = len(api.QUESTIONS[question])
        opts = letters_of(question)
        try:
            reply = api.ask_probabilities(self.ask[question], image, opts, max_tokens=1)
        except Exception:
            return [api.NO_VALUE] * k
        probs = token_probs(reply, opts)
        total = sum(probs.values())
        if total <= 0:
            return [api.NO_VALUE] * k
        m = float(M[question])
        vals = []
        for i in range(k):
            vals.append(sum(p * CODES[question][LETTERS.index(t)][i] / m for t, p in probs.items()) / total)
        return vals

    def forward(self, image):
        found = {q: self.question_values(q, image) for q in api.QUESTIONS}
        return api.result(api.clip(api.normalise(api.values(found))))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = list(fractions)[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, float(v))) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def was_asked(question, fractions):
    return all(v is not None for v in list(fractions)[api.question_slice(question)])


def dither(tag, fractions):
    """A fixed number in [0, 1) computed from `tag` and the fractions (FNV-1a hash plus a final mix); the same
    arguments always give the same number."""
    text = tag + "|" + ",".join("-" if v is None else format(float(v), ".6f") for v in list(fractions))
    h = 2166136261
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 16777619) % 4294967296
    h ^= h >> 16
    h = (h * 73244475) % 4294967296
    h ^= h >> 16
    return (h + 0.5) / 4294967296.0


def split_of(question, fractions, tag):
    """The dithered split of M[question] volunteers (systematic sampling with an offset hashed from `tag`)."""
    s = shares(question, fractions)
    m = M[question]
    u = dither(tag, fractions)
    out, acc, prev = [], 0.0, 0
    for i, v in enumerate(s):
        acc += v
        cur = m if i == len(s) - 1 else min(m, int(math.floor(m * acc + u)))
        out.append(max(0, cur - prev))
        prev = max(prev, cur)
    return tuple(out)


def letter_of(question, fractions, tag):
    if not was_asked(question, fractions):
        return "-"
    return LETTERS[CODES[question].index(split_of(question, fractions, tag))]


def block(fractions):
    return "\n".join(LABELS[i] + " " + letter_of(q, fractions, "line|" + q) for i, q in enumerate(ORDER))


def asked_question(request_text):
    for line in (request_text or "").splitlines():
        s = line.strip()
        if s.startswith("Question:"):
            words = s[len("Question:"):].split()
            if words and words[0] in api.QUESTIONS:
                return words[0]
    return None


def target_reply(request_text, fractions):
    """Each request names one question (its line "Question: <q>"). The target is a first line and then ten lines.
    The first line is one letter, the code of a split of m volunteers over the question's answers (m = 19 for 2
    answers, 4 for 3, 3 for 4, 1 for 6; codes A, B, ... in the order of `splits`: first answer's count from m down
    to 0, then the next answer likewise). The split is drawn by systematic sampling: with S_i the cumulative share
    of the first i answers and u in [0, 1) a fixed hash of the question name and the galaxy's 30 fractions,
    count_i = floor(m*S_i + u) - floor(m*S_(i-1) + u) (the last cumulative value taken as exactly m). If nobody was
    asked that question for this galaxy (fractions None) the first line is '-' instead. The ten lines are
    "<L> <letter>", L = a..j in the order of api.QUESTIONS, the letter being that question's code by the same rule
    but with its own offset (a fixed hash of "line|<question>" and the fractions), or '-' for a question nobody was
    asked. A request whose question cannot be read from its text gets only the ten lines."""
    q = asked_question(request_text)
    if q is not None:
        return letter_of(q, fractions, q) + "\n" + block(fractions)
    return block(fractions)
