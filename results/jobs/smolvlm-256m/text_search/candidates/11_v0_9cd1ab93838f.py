"""One call per question, all ten questions every time, so no place is left without a value. The reply is ONE
letter, and the letter is a code for how m volunteers split over the question's answers. The instruction lists
the codes: for smooth-or-featured with m = 4, "A=400 B=310 C=301 D=220 ..." (counts per answer in answer order).
The value of each answer is the expected value, over the probabilities of the code letters, of the share the
letter stands for (count / m).

Why:
 * The probability readout of a single token is the readout that has worked (d02475881828, 0.2547), but it spent
   one call and one image pass per ANSWER (about 19 per galaxy), and each training pair carried one answer.
   Here a pair carries the whole question, and a galaxy needs 10 calls (95287c's per-question calls scored the 300
   in 90 s).
 * 95287c's per-question letters collapsed to a constant: its target was ONE dithered volunteer's answer, too
   little information per pair. Here the target is m dithered volunteers. The split is drawn by systematic sampling
   with a fixed hash offset u: counts c_i = floor(m*S_i + u) - floor(m*S_(i-1) + u), with S the cumulative shares.
   The counts always sum to m, and over galaxies E[c_i] = m*share_i exactly. The expected value over the letter
   probabilities therefore estimates the mean share without bias, at the resolution the codes allow.
 * m is the largest number of volunteers whose splits fit in 20 letters (the probability readout returns at most
   20 tokens): m = 9 for 2 answers (10 codes), 4 for 3 answers (15), 3 for 4 answers (20), 1 for 6 answers (6).
   The codes are an enumeration of all splits, not fitted values.

Read-out: per question, sum over code letters of P(letter) * count_i / m, with the probabilities of the listed
letters divided by their total; each question divided by its sum; clipped. A question whose probabilities could not
be read stays without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("One call per question (10, none missing): reply = one letter coding how m volunteers split (codes listed in "
        "the request); value = expected split over letter probabilities; targets by systematic dithered sampling.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 512}}, 'lora_rank': 64, 'lr': 0.0006, 'batch_size': 32,
          'warmup_steps': 40, 'augment': 'flip_rot'}

LETTERS = "ABCDEFGHIJKLMNOPQRST"


def volunteers(k):
    """The largest m (at most 9) whose splits over k answers fit in the 20 code letters."""
    m = 1
    while m < 9 and math.comb(m + 1 + k - 1, k - 1) <= len(LETTERS):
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
    m = M[question]
    codes = " ".join(LETTERS[i] + "=" + "".join(str(c) for c in code) for i, code in enumerate(CODES[question]))
    return ("Question: " + question + "\n"
            "Galaxy Zoo volunteers were asked '" + question + "' about this SDSS galaxy (answers: "
            + ", ".join(api.QUESTIONS[question]) + "). Imagine " + str(m) + " volunteers splitting in proportion to "
            "all the votes. Reply with one letter, the code of that split; each digit is the number of the " + str(m)
            + " who chose that answer, in the order listed (count/" + str(m) + " = the share): " + codes)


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


def split_of(question, fractions):
    """The dithered split of M[question] volunteers (systematic sampling with offset u)."""
    s = shares(question, fractions)
    m = M[question]
    u = dither(question, fractions)
    out, acc, prev = [], 0.0, 0
    for i, v in enumerate(s):
        acc += v
        cur = m if i == len(s) - 1 else min(m, int(math.floor(m * acc + u)))
        out.append(max(0, cur - prev))
        prev = max(prev, cur)
    return tuple(out)


def code_of(question, fractions):
    return LETTERS[CODES[question].index(split_of(question, fractions))]


def asked_question(request_text):
    for line in (request_text or "").splitlines():
        s = line.strip()
        if s.startswith("Question:"):
            words = s[len("Question:"):].split()
            if words and words[0] in api.QUESTIONS:
                return words[0]
    return None


def target_reply(request_text, fractions):
    """Each request names one question (its line "Question: <q>"). The target is one letter, the code of a split of
    m volunteers over the question's answers (m = 9 for 2 answers, 4 for 3, 3 for 4, 1 for 6; codes A, B, ... in
    the order of `splits`, as the request lists them). The split is drawn by systematic sampling: with S_i the
    cumulative share of the first i answers and u in [0, 1) a fixed hash of the question name and the galaxy's 30
    fractions, count_i = floor(m*S_i + u) - floor(m*S_(i-1) + u) (the last cumulative value taken as exactly m), so
    over galaxies the expected count is m*share. A question nobody was asked for this galaxy (fractions None) uses
    equal shares 1/k under the same rule. A request whose question cannot be read from its text gets ten lines
    "<question>: <letter>", one per question in the order of api.QUESTIONS, by the same rule."""
    q = asked_question(request_text)
    if q is not None:
        return code_of(q, fractions)
    return "\n".join(qq + ": " + code_of(qq, fractions) for qq in api.QUESTIONS)
