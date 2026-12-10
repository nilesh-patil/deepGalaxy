"""One call per question, all ten every time. The reply is one letter: the code of how m volunteers split over the
question's answers, or '-' if nobody was asked the question. Each answer's value is the expected share over the
code-letter probabilities (9cd1ab93838f's readout, 0.2371).

Why this direction: the 20-minute adapter is undertrained. 9cd1ab93838f saw about 44k of its 200k pairs, about 36
pairs a second. Its request spends 100+ text tokens listing every code (20 codes of four digits for bulge-size).
A fine-tuned model does not need the table spelled out: the codes are a fixed enumeration per question and are
learned from the pairs. Here the request is the question, its answers, m, and one sentence stating the
enumeration rule, about a third as long, and the target is a single token. That gives more pairs per second.
The config is the most aggressive LM-only one tried: rank 128, lr 1e-3, batch 48, and exact 90-degree rotations
(no interpolation blur). It tests whether the LM-only runs at lr 5-6e-4 were simply too slow for 20 minutes.

'-' for an unasked question: it is not a code letter, and the readout uses only the code letters divided by their
total. It thus estimates the split among galaxies where the question was asked, the only ones scored, instead of
being pulled toward equal shares, as with 9cd1ab93838f's equal-shares targets.

Codes: m volunteers (9 for 2 answers, 4 for 3, 3 for 4, 1 for 6) split by systematic sampling with a fixed hash
offset, so over galaxies the expected count is m*share.

Read-out: per question, sum over code letters of P(letter) * count_i / m, the listed letters' probabilities divided
by their total; each question divided by its sum; clipped. A question whose probabilities could not be read stays
without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("Per-question split-code letter via probabilities, '-' for unasked; very short request and one-token target "
        "for throughput; aggressive LM-only LoRA (rank 128, lr 1e-3, batch 48, exact rot90).")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 512}}, 'lora_rank': 128, 'lr': 0.001, 'batch_size': 48,
          'warmup_steps': 60, 'augment': 'flip_rot90'}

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
    return ("Question: " + question + "\nAnswers: " + ", ".join(api.QUESTIONS[question]) + "\n"
            "One letter: how " + str(M[question]) + " Galaxy Zoo volunteers split over these answers for this galaxy. "
            "Letters A, B, ... list the splits by count per answer, first answer's count from high to low, then the "
            "next. '-' if not asked.")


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


def letter_of(question, fractions):
    if not was_asked(question, fractions):
        return "-"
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
    m volunteers over the question's answers (m = 9 for 2 answers, 4 for 3, 3 for 4, 1 for 6; codes A, B, ... in the
    order of `splits`: first answer's count from m down to 0, then the next answer likewise). The split is drawn by
    systematic sampling: with S_i the cumulative share of the first i answers and u in [0, 1) a fixed hash of the
    question name and the galaxy's 30 fractions, count_i = floor(m*S_i + u) - floor(m*S_(i-1) + u) (the last
    cumulative value taken as exactly m), so over galaxies the expected count is m*share. If nobody was asked that
    question for this galaxy (fractions None) the target is '-'. A request whose question cannot be read from its
    text gets ten lines "<question>: <letter or ->", one per question in the order of api.QUESTIONS, by the same
    rule."""
    q = asked_question(request_text)
    if q is not None:
        return letter_of(q, fractions)
    return "\n".join(qq + ": " + letter_of(qq, fractions) for qq in api.QUESTIONS)
