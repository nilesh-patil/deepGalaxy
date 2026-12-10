"""One call per question, all ten every time. The reply's first token is a split-code letter, read through its
probabilities (9cd1ab93838f's readout). It is trained with '-' for a question nobody was asked and with the galaxy's
full ten-line ninths block after the letter. The difference from the other candidates of this round is image
resolution.

Why: at longest edge 512 the whole cutout is one 512 px tile. SigLIP's 1024 patches are pixel-shuffled into only 64
tokens for the LM, and fine structure (bars, arm count, bulge size, winding) has to survive that 16-fold squeeze.
At longest edge 1024 the processor makes a 2x2 grid of tiles plus a global view: 320 tokens. Each quarter of the
galaxy gets 64 tokens of its own, and the global view keeps the whole shape. The only earlier resolution test
(0ec781cd3b8f, 1536 px) used a greedy digit readout and got 409 steps, so it says little about resolution itself.
Here the readout is the best one and the targets carry about 30 labels per image pass, which offsets the fewer
pairs a 20-minute run sees. The vision tower stays frozen (no stored activations). Batch 16 is about 8k LM tokens,
well below the length the 1024 px example-image run ran out of memory at.

'-' for an unasked question: such targets are not a code letter, and the readout uses only the code letters
divided by their total. It thus estimates the split among galaxies where the question was asked, the only ones
scored.

Codes: m volunteers (9 for 2 answers, 4 for 3, 3 for 4, 1 for 6) split by systematic sampling with a fixed hash
offset, so over galaxies the expected count is m*share.

Read-out: per question, sum over code letters of P(letter) * count_i / m, the listed letters' probabilities divided
by their total; each question divided by its sum; clipped. A question whose probabilities could not be read stays
without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("Split-code letter per question via probabilities, '-' for unasked + full ninths block targets, at 1024 px "
        "(2x2 tiles + global view = 320 image tokens) to keep fine structure through the pixel shuffle.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 1024}}, 'lora_rank': 64, 'lr': 0.0006, 'batch_size': 16,
          'warmup_steps': 30, 'augment': 'flip_rot'}

LETTERS = "ABCDEFGHIJKLMNOPQRST"
ORDER = list(api.QUESTIONS)
LABELS = "abcdefghij"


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
    m = str(M[question])
    codes = " ".join(LETTERS[i] + "=" + "".join(str(c) for c in code) for i, code in enumerate(CODES[question]))
    return ("Question: " + question + "\n"
            "Galaxy Zoo volunteers were asked '" + question + "' about this SDSS galaxy (answers: "
            + ", ".join(api.QUESTIONS[question]) + "). First line: one letter, the code of how " + m + " volunteers "
            "split in proportion to all the votes (each digit is how many of the " + m + " chose that answer, in the "
            "order listed): " + codes + "; or '-' if nobody was asked this question. Then ten lines a-j, one per "
            "question in Galaxy Zoo order: the line's letter, a space, one digit per answer (its share in ninths, "
            "0 = nobody, 9 = everybody), or '-' if the question was not asked.")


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


def code_of(question, fractions):
    return LETTERS[CODES[question].index(split_of(question, fractions))]


def ninths(question, answer, fractions):
    s = shares(question, fractions)[list(api.QUESTIONS[question]).index(answer)]
    d = int(math.floor(9.0 * s + dither(question + "|" + answer, fractions)))
    return str(min(9, max(0, d)))


def block(fractions):
    lines = []
    for i, q in enumerate(ORDER):
        if was_asked(q, fractions):
            lines.append(LABELS[i] + " " + "".join(ninths(q, a, fractions) for a in api.QUESTIONS[q]))
        else:
            lines.append(LABELS[i] + " -")
    return "\n".join(lines)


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
    The first line is one letter, the code of a split of m volunteers over the question's answers (m = 9 for 2
    answers, 4 for 3, 3 for 4, 1 for 6; codes A, B, ... in the order of `splits`, as the request lists them). The
    split is drawn by systematic sampling: with S_i the cumulative share of the first i answers and u in [0, 1) a
    fixed hash of the question name and the galaxy's 30 fractions, count_i = floor(m*S_i + u) - floor(m*S_(i-1) + u)
    (the last cumulative value taken as exactly m). If nobody was asked that question for this galaxy (fractions
    None), the first line is '-' instead. The ten lines are "<L> <digits>", L = a..j in the order of api.QUESTIONS,
    one digit per answer, floor(9*share + v) at most 9 with v in [0, 1) a fixed hash of (question, answer,
    fractions). A question nobody was asked is written "<L> -". A request whose question cannot be read from its
    text gets only the ten lines."""
    q = asked_question(request_text)
    if q is not None:
        first = code_of(q, fractions) if was_asked(q, fractions) else "-"
        return first + "\n" + block(fractions)
    return block(fractions)
