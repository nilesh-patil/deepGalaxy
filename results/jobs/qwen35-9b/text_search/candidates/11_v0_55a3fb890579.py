"""One call per question. The reply is one code letter that names a whole vote split, and the values are read
as the expected split over the code letters' probabilities.

Why. The one-volunteer letter is a noisy label: one draw per training pair. Here each question has a small grid of
splits, called codes. A code gives how many of n equal parts of the votes went to each answer, and n is the
largest grid with at most 20 codes (the readable top log-probabilities):
* tenths for two answers (11 codes);
* quarters for three (15);
* thirds for four (20);
* single parts for six (6).
The request lists the codes, so each letter states a split. The target is the grid point reached by dithering
the real split. Each answer's n * share is rounded down, and the parts left over go to answers by systematic
sampling over the remainders at a hashed position. Each answer's expected count is exactly n * share, so the
labels are deterministic and unbiased. They carry the full split of the question in one token, with no
volunteer draw.

Readout. One call per reached question, one token. Each answer's value is the expected value, over the
probabilities of the code letters, of the share that code states for it. The values are divided by the
question's sum and clipped. Every answer with a value above zero opens its follow-ups. A question whose codes had
no probability stays without values.

Config: the best file's recipe (vision LoRA) at 384 px, batch 4 with gradient checkpointing, because the code
lists make requests longer.
"""

import math
import re
import string

import dspy

from search import program_api as api

IDEA = "One call per question whose reply is one code letter naming a vote split on a small grid; trained on unbiased dithered grid points; read as the expected split over the code-letter probabilities."

CONFIG = {
    "image_size": 384,
    "train_vision": True,
    "lora_rank": 16,
    "lora_layers": "all",
    "lr": 1e-4,
    "batch_size": 4,
    "grad_accum": 1,
    "grad_checkpoint": True,
    "augment": "flip_rot90",
    "warmup_steps": 20,
}

LETTERS = string.ascii_uppercase
QUESTION_IDS = tuple(api.QUESTIONS)
QID = re.compile(r"Question id: ([A-Za-z0-9_-]+)")


def compositions(n, k):
    """Every way to give n parts to k answers, the first answer's count descending."""
    if k == 1:
        return [(n,)]
    out = []
    for first in range(n, -1, -1):
        for rest in compositions(n - first, k - 1):
            out.append((first,) + rest)
    return out


def resolution(k):
    n = 1
    while n < 10 and len(compositions(n + 1, k)) <= api.MAX_TOP_LOGPROBS:
        n += 1
    return n


PARTS = {q: resolution(len(api.QUESTIONS[q])) for q in api.QUESTIONS}
GRID = {q: compositions(PARTS[q], len(api.QUESTIONS[q])) for q in api.QUESTIONS}
INDEX = {q: {vec: i for i, vec in enumerate(GRID[q])} for q in api.QUESTIONS}


def parents(question):
    return [(q, a) for (q, a), follow in api.FOLLOW_UP.items() if question in follow]


def instructions(question):
    answers = api.QUESTIONS[question]
    n = PARTS[question]
    codes = ", ".join(LETTERS[i] + "=" + "/".join(str(c) for c in vec) for i, vec in enumerate(GRID[question]))
    reached = parents(question)
    context = ""
    if 0 < len(reached) <= 2:
        context = (" It is asked only of volunteers who had answered "
                   + " or ".join("'" + a + "' to '" + q + "'" for q, a in reached) + ".")
    return ("SDSS galaxy image. Question id: " + question + ".\n"
            "Galaxy Zoo volunteers were asked '" + question.replace("-", " ") + "'." + context
            + " Each code below says how many of " + str(n) + " equal parts of their votes went to each answer, "
            "in the order " + "/".join(answers) + ":\n" + codes
            + "\nReply with the letter of the code closest to how the volunteers voted, and nothing else.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        """Each answer's expected share over the probabilities of the code letters."""
        k = len(api.QUESTIONS[question])
        vecs = GRID[question]
        n = PARTS[question]
        codes = [LETTERS[i] for i in range(len(vecs))]
        try:
            probs = api.ask_probabilities(self.ask[question], image, codes, max_tokens=1)
        except Exception:
            probs = None
        if not isinstance(probs, dict):
            return [api.NO_VALUE] * k
        total, acc = 0.0, [0.0] * k
        for code, vec in zip(codes, vecs):
            p = probs.get(code)
            if p is None:
                continue
            try:
                p = float(p)
            except Exception:
                continue
            if not p >= 0:
                continue
            total += p
            for i in range(k):
                acc[i] += p * vec[i] / n
        if total <= 0:
            return [api.NO_VALUE] * k
        return [v / total for v in acc]

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = self.read(q, image)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def question_of(request_text):
    m = QID.search(request_text or "")
    if m and m.group(1) in api.QUESTIONS:
        return m.group(1)
    return None


def shares_of(question, fractions):
    vals = list(fractions[api.question_slice(question)])
    if any(v is None for v in vals):
        return None
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    if total <= 0:
        return None
    return [v / total for v in vals]


def position(fractions, salt):
    """A fixed position in [0, 1) from the galaxy's fractions and a salt (a deterministic arithmetic hash)."""
    x = 0.0
    for j, v in enumerate(fractions):
        if v is not None:
            x += float(v) * (j + 1.6180339887)
    x += salt * 0.7548776662
    return (x * 7919.0) % 1.0


def dithered(shares, n, u):
    """Counts summing to n: floor(n * share) per answer, plus one more part for the answers whose cumulative
    remainder intervals hold the positions u, u + 1, ... (systematic sampling, so the expected count is n * share)."""
    k = len(shares)
    x = [n * s for s in shares]
    base = [min(n, int(math.floor(v))) for v in x]
    frac = [max(0.0, v - b) for v, b in zip(x, base)]
    left = n - sum(base)
    extra = [0] * k
    given, cum = 0, 0.0
    for i, f in enumerate(frac):
        cum += f
        while given < left and u + given < cum and extra[i] == 0:
            extra[i] += 1
            given += 1
    while given < left:
        i = max(range(k), key=lambda j: (frac[j] - extra[j], -j))
        extra[i] += 1
        given += 1
    counts = [b + e for b, e in zip(base, extra)]
    while sum(counts) > n:
        i = max(range(k), key=lambda j: counts[j])
        counts[i] -= 1
    return tuple(counts)


def target_reply(request_text, fractions):
    """Every request asks about one question, named in the request text ("Question id: <question>"). The target
    is one capital letter: the code (A, B, C ... in the order of GRID[question], every split of n parts over the
    question's answers with the first answer's count descending) of the dithered split. The split is computed
    from the shares, each clipped to [0, 1] and divided by the question's sum. Each answer gets
    floor(n * share) parts. The remaining parts go to the answers whose intervals of the cumulative remainders
    hold the positions u, u + 1, ..., where u = frac(7919 * (sum over the galaxy's known fractions f_j of
    f_j * (j + 1.618...) + (question index + 1) * 0.7548...)). u is a fixed arithmetic function of the arguments
    with no randomness, so the same arguments always give the same letter. When nobody was asked the question
    for this galaxy (its fractions are None) or its shares sum to 0, the target is the code of equal shares 1/k
    dithered the same way. When the question cannot be read from the request, the target is "A"."""
    question = question_of(request_text)
    if question is None:
        return LETTERS[0]
    k = len(api.QUESTIONS[question])
    shares = shares_of(question, fractions)
    if shares is None:
        shares = [1.0 / k] * k
    u = position(fractions, QUESTION_IDS.index(question) + 1)
    vec = dithered(shares, PARTS[question], u)
    return LETTERS[INDEX[question].get(vec, 0)]
