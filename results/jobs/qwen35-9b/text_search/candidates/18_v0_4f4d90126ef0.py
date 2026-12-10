"""One call per question with the ten-volunteer target and first-letter probability readout of the best file.
The image is upsampled from its native 424 px to 512 px.

Why. Results so far rise with image detail:
* 416 px with vision LoRA beat 256 px and 288 px;
* the readout is a one-token prefill, so a bigger image costs little at scoring.
The features that separate galaxies (bars, arm count, winding, bulge shape) are a few pixels wide in the small
central object. At 416 px a vision token covers 32 x 32 pixels, so they fall inside one or two tokens. Upsampling
to 512 px adds no new information, but the encoder then sees the centre at a larger scale, over 256 tokens instead
of 169, and with vision LoRA it can adapt to that scale. The price is fewer galaxies in the 1200 s (batch 4 with
gradient checkpointing). The learning rate (2e-4, warmup 10) is the best file's, so it keeps learning fast.

Readout. Each reached question is one call with max_tokens=1. Its option-letter probabilities are the values,
divided by the question's sum and clipped. Every option with a probability above zero opens its follow-ups. An
option without a probability stays without a value. The longer requests should take about 700 s of the 1200 s to
score.
"""

import re
import string

import dspy

from search import program_api as api

IDEA = "Best ten-volunteer first-letter readout with images upsampled to 512px (256 vision tokens) and vision LoRA, lr 2e-4: small morphology spans more tokens; 1-token readout."

CONFIG = {
    "image_size": 512,
    "train_vision": True,
    "lora_rank": 16,
    "lora_layers": "all",
    "lr": 2e-4,
    "batch_size": 4,
    "grad_accum": 1,
    "grad_checkpoint": True,
    "augment": "flip_rot90",
    "warmup_steps": 10,
}

LETTERS = string.ascii_uppercase
VOLUNTEERS = 10
QUESTION_IDS = tuple(api.QUESTIONS)
QID = re.compile(r"Question id: ([A-Za-z0-9_-]+)")

GLOSS = {
    "smooth-or-featured": "Is the galaxy simply smooth, does it show a disk or features, or is it a star or artifact?",
    "disk-edge-on": "Is the disk seen exactly edge-on?",
    "has-spiral-arms": "Are there spiral arms?",
    "bar": "Is there a bar through the centre?",
    "bulge-size": "How prominent is the central bulge?",
    "something-odd": "Is there anything odd, such as a merger, ring, dust lane or disturbance?",
    "how-rounded": "How round is the smooth galaxy?",
    "bulge-shape": "What shape is the bulge of the edge-on disk?",
    "spiral-winding": "How tightly wound are the spiral arms?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def instructions(question):
    answers = api.QUESTIONS[question]
    options = "\n".join(LETTERS[i] + ": " + a for i, a in enumerate(answers))
    gloss = GLOSS.get(question, "")
    return ("SDSS galaxy image. Question id: " + question + ".\n"
            "Ten Galaxy Zoo volunteers were asked '" + question.replace("-", " ") + "'"
            + (" (" + gloss + ")" if gloss else "") + ". Options:\n" + options
            + "\nWrite the letters the ten volunteers chose, in the order they answered, separated by single "
            "spaces, and nothing else.")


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


def position(fractions, salt):
    """A fixed position in [0, 1) from the galaxy's fractions and a salt (a deterministic arithmetic hash)."""
    x = 0.0
    for j, v in enumerate(fractions):
        if v is not None:
            x += float(v) * (j + 1.6180339887)
    x += salt * 0.7548776662
    return (x * 7919.0) % 1.0


def pick(shares, p):
    """The index of the answer whose interval of the cumulative shares holds p (answers with zero share skipped)."""
    cum, chosen = 0.0, None
    for i, s in enumerate(shares):
        if s <= 0:
            continue
        cum += s
        chosen = i
        if p < cum:
            break
    return chosen if chosen is not None else 0


def target_reply(request_text, fractions):
    """Every request asks about one question, named in the request text ("Question id: <question>"). The target
    is ten capital letters separated by single spaces. Each is the letter (A, B, C ... in the order of
    api.QUESTIONS[question]) of the answer whose interval of the cumulative vote shares holds the position
    (u + j) / 10, j = 0 ... 9. The shares are each clipped to [0, 1] and divided by the question's sum, and answers
    with zero share are skipped. The letters are written in the order j = (s + 3 t) mod 10 for t = 0 ... 9, with
    s = floor(10 v). u and v are frac(7919 * (sum over the galaxy's known fractions f_j of f_j * (j + 1.618...)
    + salt * 0.7548...)), with salt = question index + 1 for u and question index + 41.5 for v. These are fixed
    arithmetic functions of the arguments with no randomness, so the same arguments always give the same text.
    When the question cannot be read from the request, or nobody was asked it for this galaxy (its fractions are
    None) or its shares sum to 0, the target is ten letters "A"."""
    question = question_of(request_text)
    shares = shares_of(question, fractions) if question is not None else None
    if shares is None:
        return " ".join(LETTERS[0] for _ in range(VOLUNTEERS))
    qi = QUESTION_IDS.index(question)
    u = position(fractions, qi + 1)
    start = int(VOLUNTEERS * position(fractions, qi + 41.5)) % VOLUNTEERS
    letters = []
    for t in range(VOLUNTEERS):
        j = (start + 3 * t) % VOLUNTEERS
        letters.append(LETTERS[pick(shares, (u + j) / VOLUNTEERS)])
    return " ".join(letters)
