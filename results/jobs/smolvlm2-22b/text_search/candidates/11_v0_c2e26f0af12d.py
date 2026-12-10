"""One call per galaxy, sampled. The reply is one line of ten symbols, one per question in the order of
api.QUESTIONS. Each symbol is the letter of the answer one volunteer gave to that question (A = first answer,
B = second, ...), or "-" for a question nobody was asked.

The training target fixes, per galaxy and question, which volunteer is named: their position in the
answer-ordered list of volunteers is a fixed function of the galaxy's own vote fractions. Across galaxies, a
question's letter is answer a with probability equal to a's share. A model trained with cross-entropy therefore
learns, letter by letter, the distribution of the volunteers' answers. Sampling at temperature 1.0 draws from
it.

Each sampled line becomes indicator values: 1 for the written answer, 0 for the question's other answers, none
for "-". The plain mean over 16 samples, place by place over the samples that answered there, is the estimated
vote fraction.

One training pair teaches all ten questions with a ~12-token target, so 20 minutes see many more galaxies than
per-answer programs. The reply is short, which keeps sampling cheap. Batch 8 with accumulation 2 keeps memory
well below the earlier out-of-memory runs."""

import re
import string

import dspy

from search import program_api as api

IDEA = ("One sampled call per galaxy writes one simulated volunteer's answer letter per question (10 symbols); "
        "plain mean of 16 samples at T=1 gives the vote shares; 10 labels per training pair; 384 px.")

SAMPLES = 16

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lora_rank': 16, 'lr': 0.0003, 'batch_size': 8,
          'grad_accum': 2, 'warmup_steps': 20, 'augment': 'flip_rot90'}

LETTERS = string.ascii_uppercase


def letters(question):
    return [LETTERS[i] for i in range(len(api.QUESTIONS[question]))]


def spec():
    return "\n".join(q + ": " + " ".join(L + "=" + a for L, a in zip(letters(q), api.QUESTIONS[q]))
                     for q in api.QUESTIONS)


INSTRUCTION = ("SDSS galaxy image. For each Galaxy Zoo question below, in this order, give the letter of the "
               "answer of one volunteer among those asked it, or - if nobody would have been asked it. Reply with "
               "the ten symbols on one line separated by spaces, nothing else.\n")


def read_line(text):
    """Ten symbols in question order -> indicator values (1 for the written answer, 0 for the others); '-' or an
    unknown symbol gives no value for that question. A reply without exactly ten symbols gives None."""
    toks = [t for t in re.split(r"\s+", str(text or "").strip()) if t]
    if len(toks) != len(api.QUESTIONS):
        return None
    vals = [api.NO_VALUE] * api.N_VALUES
    for q, t in zip(api.QUESTIONS, toks):
        opts = letters(q)
        if t in opts:
            idx = opts.index(t)
            vals[api.question_slice(q)] = [1.0 if i == idx else 0.0 for i in range(len(opts))]
    return vals


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTION + spec()))

    def forward(self, image):
        try:
            replies = api.ask_samples(self.predict, image, n=SAMPLES, temperature=1.0)
        except Exception:
            replies = []
        per = [v for v in (read_line(r) for r in replies) if v is not None]
        if not per:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.mean(per)))


def shares(question, fractions):
    """The volunteers' shares of one question (clipped, divided by their sum); None when nobody was asked it."""
    values = list(fractions[api.question_slice(question)])
    if not values or any(v is None for v in values):
        return None
    values = [min(1.0, max(0.0, float(v))) for v in values]
    total = sum(values)
    if total <= 0:
        return None
    return [v / total for v in values]


def position(fractions, salt):
    """A fixed number in [0, 1) computed from the galaxy's vote fractions (rounded to 1/1000) and a salt."""
    acc = 7 + 31 * salt
    for i, v in enumerate(fractions):
        n = -1 if v is None else int(round(1000 * min(1.0, max(0.0, float(v)))))
        acc = (acc * 1000003 + n + 2 + i) % 2147483647
    acc = (acc * 48271 + salt) % 2147483647
    return acc / 2147483647.0


def pick(s, u):
    """Index of the answer of the volunteer at position u in the answer-ordered list (cumulative shares)."""
    c, last = 0.0, 0
    for i, v in enumerate(s):
        if v > 0:
            last = i
        c += v
        if u < c and v > 0:
            return i
    return last


def target_reply(request_text, fractions):
    """There is one kind of request, so request_text is not needed. The target is one line of ten symbols
    separated by single spaces, one per question in the order of api.QUESTIONS. For a question the volunteers
    were asked, the symbol is the letter (A = first answer, ...) chosen by the volunteer at position u of the
    answer-ordered list of those asked. u is a fixed number in [0, 1) computed from the galaxy's vote fractions
    and the question's index; the chosen answer is the first whose cumulative share exceeds u. A question
    nobody was asked (its fractions are None) gets "-"."""
    out = []
    for i, q in enumerate(api.QUESTIONS):
        s = shares(q, fractions)
        out.append("-" if s is None else letters(q)[pick(s, position(fractions, i))])
    return " ".join(out)
