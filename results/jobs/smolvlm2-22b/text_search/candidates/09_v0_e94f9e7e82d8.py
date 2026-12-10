"""One call per question, asked where the tree reaches it.

Each request names one question and lists its answers as letters (A, B, ...). The model is trained to name the
answer of one volunteer among those who were asked. Which volunteer is fixed per galaxy: their position in the
answer-ordered list of volunteers is a fixed function of the galaxy's own vote fractions. Across galaxies, the
target letter is answer a with probability equal to a's vote share. So cross-entropy training makes the
probability of letter a an estimate of the expected share of a for that image, which is what RMSE rewards. One
training pair also teaches every answer of a question at once.

The program reads the probabilities of the letter tokens for the first written token. A letter's probability,
taken over the letters only, is the expected value of "the volunteer chose this answer". The question's values
are then divided by their sum and clipped.

Training pairs come from running this program against a stand-in that writes the target. A question nobody was
asked has target "-": its letters get no probability, so its follow-ups are not asked, and unasked branches do
not take up training steps. The trained model always gives the letters some probability, so at scoring the walk
reaches every question. Scoring is 10 short calls per galaxy (one new token each)."""

import math
import string

import dspy

from search import program_api as api

IDEA = ("One call per question: the model names one volunteer's answer as a letter (volunteer position fixed per "
        "galaxy), so letter probabilities learn the expected vote share; tree walk, 10 calls/galaxy, 384 px.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lora_rank': 16, 'lr': 0.0003, 'batch_size': 16,
          'warmup_steps': 30, 'augment': 'flip_rot90'}

LETTERS = string.ascii_uppercase


def letters(question):
    return [LETTERS[i] for i in range(len(api.QUESTIONS[question]))]


def marker(question):
    return "[question=" + question + "]"


def instruction(question):
    opts = ", ".join(L + "=" + a for L, a in zip(letters(question), api.QUESTIONS[question]))
    return ("SDSS galaxy image. Galaxy Zoo volunteers were asked '" + question + "' (" + opts + "). Name the answer "
            "of one volunteer picked among those asked: reply with its single letter, or - if nobody would have "
            "been asked this question.\n" + marker(question))


def probabilities(reply):
    probs = reply
    if isinstance(reply, dict):
        for name in ("probabilities", "probs"):
            if isinstance(reply.get(name), dict):
                probs = reply[name]
    if not isinstance(probs, dict):
        return {}
    clean = {}
    for k, v in probs.items():
        try:
            p = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(p) or p <= 0:
            continue
        name = str(k).strip()
        clean[name] = clean.get(name, 0.0) + p
    return clean


def letter_values(reply, question):
    """Probability of each answer's letter, taken over the letters only; None for all where no letter has any."""
    probs = probabilities(reply)
    ps = [probs.get(L, 0.0) for L in letters(question)]
    total = sum(ps)
    if total <= 0:
        return [api.NO_VALUE] * len(ps)
    return [p / total for p in ps]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            try:
                reply = api.ask_probabilities(self.ask[q], image, options=letters(q) + ["-"], max_tokens=1)
            except Exception:
                reply = None
            vals = letter_values(reply, q)
            found[q] = vals
            if any(v is not None for v in vals):
                for a in api.QUESTIONS[q]:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.clip(api.values(found)))))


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
    """Each request names one question by its marker "[question=<q>]" in request_text. The target is the single
    letter (A = first answer of q, B = second, ...) chosen by the volunteer at position u of the answer-ordered
    list of volunteers asked q. u is a fixed number in [0, 1) computed from the galaxy's vote fractions and the
    question's index; the chosen answer is the first whose cumulative share exceeds u. When nobody was asked the
    question (its fractions are None), or the request names no question, the target is "-"."""
    text = str(request_text or "")
    for i, q in enumerate(api.QUESTIONS):
        if marker(q) in text:
            s = shares(q, fractions)
            if s is None:
                return "-"
            return letters(q)[pick(s, position(fractions, i))]
    return "-"
