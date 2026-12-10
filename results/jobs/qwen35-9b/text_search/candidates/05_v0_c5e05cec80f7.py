"""One call per question, walking the question tree. Each call asks which option ONE volunteer chose, and the
reply is read from the probabilities of the option letters, not from written percentages.

Why. A greedy text reply gives the mode of what the adapter learned, but RMSE rewards the mean. A vote fraction
is the probability that a volunteer picks an answer. So the probability the model gives each option letter is
itself the estimate, and it is read in one forward pass with no long decode.

Training targets. target_reply answers each per-question request with the letter of one volunteer's answer. It
takes the answer that sits at a fixed position u of the question's cumulative vote shares. u is in [0, 1) and is
computed from the galaxy's own 30 fractions and the question by a fixed arithmetic hash, so there is no random
module and the text is the same on every call. Over many galaxies the letter is answer a about as often as a's
share. Cross-entropy on these letters is therefore a proper scoring rule for the vote fractions, and the trained
letter probabilities estimate the shares. During training the stand-in answers with that letter, so the program
walks one volunteer's path down the tree and asks follow-ups the way volunteers reached them.

Scoring. Each reached question is one call with max_tokens=1. Every option with a letter probability above zero
opens its follow-ups. A question's values are the option probabilities (the expected value of each answer's
indicator over the answer tokens), divided by their sum and clipped. An option without a probability stays
without a value.

Config. 256 px is 64 image tokens. With short requests and batch 10 with gradient checkpointing, a step is about
1,600 tokens, below the 1,900 of the one config known to fit (the three earlier OOMs had about 3,000 tokens and
no checkpointing).
"""

import re
import string

import dspy

from search import program_api as api

IDEA = "Per-question call asking which option ONE volunteer chose; trained on a hashed volunteer draw from the vote shares; read option-letter probabilities (1-token prefill calls) as the fractions."

CONFIG = {
    "image_size": 256,
    "lora_rank": 16,
    "lora_layers": "all",
    "lr": 2e-4,
    "batch_size": 10,
    "grad_accum": 1,
    "grad_checkpoint": True,
    "augment": "flip_rot90",
    "warmup_steps": 20,
}

LETTERS = string.ascii_uppercase
QUESTION_IDS = tuple(api.QUESTIONS)
QID = re.compile(r"Question id: ([a-z0-9-]+)")


def parents(question):
    return [(q, a) for (q, a), follow in api.FOLLOW_UP.items() if question in follow]


def instructions(question):
    answers = api.QUESTIONS[question]
    options = "\n".join(LETTERS[i] + ": " + a for i, a in enumerate(answers))
    reached = parents(question)
    context = ""
    if 0 < len(reached) <= 2:
        context = (" It is asked only of volunteers who had answered "
                   + " or ".join("'" + a + "' to '" + q + "'" for q, a in reached) + ".")
    return ("SDSS galaxy image. Question id: " + question + ".\n"
            "One Galaxy Zoo volunteer was asked '" + question.replace("-", " ") + "'." + context
            + " Options:\n" + options
            + "\nWhich option did this volunteer choose? Reply with its letter only.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        options = [LETTERS[i] for i in range(len(api.QUESTIONS[question]))]
        try:
            probs = api.ask_probabilities(self.ask[question], image, options, max_tokens=1)
        except Exception:
            probs = None
        if not isinstance(probs, dict):
            return [api.NO_VALUE] * len(options)
        vals = []
        for o in options:
            p = probs.get(o)
            try:
                vals.append(api.NO_VALUE if p is None else float(p))
            except Exception:
                vals.append(api.NO_VALUE)
        return vals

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


def position(question, fractions):
    """A fixed position in [0, 1) from the galaxy's fractions and the question (a deterministic hash)."""
    x = 0.0
    for j, v in enumerate(fractions):
        if v is not None:
            x += float(v) * (j + 1.6180339887)
    x += (QUESTION_IDS.index(question) + 1) * 0.7548776662
    return (x * 7919.0) % 1.0


def target_reply(request_text, fractions):
    """Every request asks about one question, named in the request text ("Question id: <question>"). The target
    is one capital letter: the letter (A, B, C ... in the order of api.QUESTIONS[question]) of the answer whose
    interval of the cumulative vote shares (each share clipped to [0, 1] and divided by the question's sum,
    answers with zero share skipped) holds the position u. u = frac(7919 * (sum over the galaxy's known
    fractions f_j of f_j * (j + 1.618...) + (question index + 1) * 0.7548...)), a fixed arithmetic function of
    the arguments with no randomness, so the same arguments always give the same letter. When the question
    cannot be read from the request, or nobody was asked it for this galaxy (its fractions are None) or its
    shares sum to 0, the target is "A"."""
    question = question_of(request_text)
    if question is None:
        return LETTERS[0]
    shares = shares_of(question, fractions)
    if shares is None:
        return LETTERS[0]
    u = position(question, fractions)
    cum, pick = 0.0, None
    for i, s in enumerate(shares):
        if s <= 0:
            continue
        cum += s
        pick = i
        if u < cum:
            break
    return LETTERS[pick if pick is not None else 0]
