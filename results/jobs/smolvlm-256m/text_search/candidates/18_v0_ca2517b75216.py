"""Two calls per question, twenty per galaxy. Each reply's first token is a split-code letter read through its
probabilities, and the two readings of a question are averaged place by place (a plain mean of calls).

Why: the first-token head of a 20-minute adapter is noisy. Two requests that code the same question differently
give two partly independent estimates of the same expected share:
 * "Order: forward" lists the answers in Galaxy Zoo order;
 * "Order: reversed" lists them in reverse, so a different letter enumeration is used.
Each has its own dither offset in training, so their target noise is independent. Averaging the two reduces the
readout's variance at no cost in bias: both estimate the same conditional mean share. Training throughput is
unchanged. Every target carries the galaxy's full ten-line ninths block after the letter, so each pair trains
all of the galaxy's labels whichever request it came from, and twice as many requests cost nothing in labels per
second. Scoring takes about 6000 short one-token calls (about 150 s).

Config: 334a380a78aa's fast LM-only config (rank 128, lr 1e-3, batch 48, exact rot90).

Codes: m volunteers (9 for 2 answers, 4 for 3, 3 for 4, 1 for 6) split by systematic sampling with a fixed hash
offset, so over galaxies the expected count is m*share. '-' marks a question nobody was asked. It is not a code
letter, and the readout divides the code letters' probabilities by their total.

Read-out: per request, sum over code letters of P(letter) * count_i / m, mapped back to the question's answer
order. Each of the two 30-value lists is divided by its question sums. The two are averaged place by place
(api.mean) and clipped. A place neither call gave stays without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("Two calls per question (answers coded forward and reversed, independent dithers), plain mean of the two "
        "expected split-code shares; full ninths block in every target; fast LM-only config.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 512}}, 'lora_rank': 128, 'lr': 0.001, 'batch_size': 48,
          'warmup_steps': 60, 'augment': 'flip_rot90'}

LETTERS = "ABCDEFGHIJKLMNOPQRST"
ORDER = list(api.QUESTIONS)
LABELS = "abcdefghij"
DIRECTIONS = ("forward", "reversed")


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


def ordered(items, direction):
    items = list(items)
    return items[::-1] if direction == "reversed" else items


def instructions(question, direction):
    return ("Question: " + question + "\nOrder: " + direction + "\nAnswers: "
            + ", ".join(ordered(api.QUESTIONS[question], direction)) + "\n"
            "First one letter: how " + str(M[question]) + " Galaxy Zoo volunteers split over these answers, in the "
            "order listed, for this galaxy. Letters A, B, ... list the splits by count per answer, first listed "
            "answer's count from high to low, then the next. '-' if not asked. Then ten lines a-j, one per question in "
            "Galaxy Zoo order: the line's letter, a space, one digit per answer in Galaxy Zoo order (its share in "
            "ninths), or '-' if not asked.")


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
        self.ask = {q + "|" + d: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, d)))
                    for q in api.QUESTIONS for d in DIRECTIONS}

    def question_values(self, question, direction, image):
        """The question's values in Galaxy Zoo answer order, read from the request coded in `direction`."""
        k = len(api.QUESTIONS[question])
        opts = letters_of(question)
        try:
            reply = api.ask_probabilities(self.ask[question + "|" + direction], image, opts, max_tokens=1)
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
        return ordered(vals, direction)

    def forward(self, image):
        lists = []
        for d in DIRECTIONS:
            found = {q: self.question_values(q, d, image) for q in api.QUESTIONS}
            lists.append(api.normalise(api.values(found)))
        return api.result(api.clip(api.mean(lists)))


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


def split_of(question, direction, fractions):
    """The dithered split of M[question] volunteers over the answers in `direction` order (systematic sampling)."""
    s = ordered(shares(question, fractions), direction)
    m = M[question]
    u = dither(question + "|" + direction, fractions)
    out, acc, prev = [], 0.0, 0
    for i, v in enumerate(s):
        acc += v
        cur = m if i == len(s) - 1 else min(m, int(math.floor(m * acc + u)))
        out.append(max(0, cur - prev))
        prev = max(prev, cur)
    return tuple(out)


def letter_of(question, direction, fractions):
    if not was_asked(question, fractions):
        return "-"
    return LETTERS[CODES[question].index(split_of(question, direction, fractions))]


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


def field_word(request_text, label):
    """The first word after `label` on the first line that starts with it; None if there is none."""
    for line in (request_text or "").splitlines():
        s = line.strip()
        if s.startswith(label):
            words = s[len(label):].split()
            return words[0] if words else None
    return None


def target_reply(request_text, fractions):
    """Each request names one question (line "Question: <q>") and a direction (line "Order: forward" or
    "Order: reversed"; forward if missing). The target is a first line and then ten lines. The first line is one
    letter, the code of a split of m volunteers over the question's answers taken in that direction (m = 9 for 2
    answers, 4 for 3, 3 for 4, 1 for 6; codes A, B, ... in the order of `splits`: first listed answer's count from
    m down to 0, then the next likewise). The split is drawn by systematic sampling over the answers in that
    direction: with S_i the cumulative share of the first i listed answers and u in [0, 1) a fixed hash of
    (question, direction, the galaxy's 30 fractions), count_i = floor(m*S_i + u) - floor(m*S_(i-1) + u) (the last
    cumulative value taken as exactly m). If nobody was asked that question for this galaxy (fractions None) the
    first line is '-' instead. The ten lines are "<L> <digits>", L = a..j in the order of api.QUESTIONS, one digit
    per answer in Galaxy Zoo order, floor(9*share + v) at most 9 with v in [0, 1) a fixed hash of (question,
    answer, fractions); a question nobody was asked is written "<L> -". A request whose question cannot be read
    from its text gets only the ten lines."""
    q = field_word(request_text, "Question:")
    if q in api.QUESTIONS:
        d = field_word(request_text, "Order:")
        if d not in DIRECTIONS:
            d = "forward"
        return letter_of(q, d, fractions) + "\n" + block(fractions)
    return block(fractions)
