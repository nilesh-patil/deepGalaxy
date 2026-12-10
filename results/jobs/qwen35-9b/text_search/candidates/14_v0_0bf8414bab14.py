"""One call per question, read from the first option letter's probabilities, as in the best file. The first
question's training target also supervises every other question the galaxy's volunteers were asked.

Why. Training is starved: the best file saw about 1,600 pairs in 1200 s, and most follow-up questions only on
the few galaxies whose one walked volunteer reached them. Every galaxy's walk starts with smooth-or-featured. So
that request's target is extended. After the ten volunteers' letters for smooth-or-featured, it writes one line
per other question that had votes for this galaxy: the question id, a colon, and the letters of five stratified
volunteers who were asked it. Each image therefore teaches the full split of all its asked questions, for about
150 extra target tokens on one request in five. The follow-up requests are unchanged (ten letters).

Readout. Only the first token of each reply is read, so the extra lines cost nothing at scoring. max_tokens is 1,
which gives the same first-token probabilities at about half the best file's scoring time. Each reached question
is one call. Its option-letter probabilities are the values, divided by the question's sum and clipped. Every
option with a probability above zero opens its follow-ups. An option without a probability stays without a value.

Config: 384 px with vision LoRA and batch 4 with gradient checkpointing, the shape of the run that trained with
requests of about 500 tokens. The longest request here is about that long.
"""

import re
import string

import dspy

from search import program_api as api

IDEA = "Best ten-volunteer letter readout, but the first request's target also lists five stratified volunteers for every other asked question: whole-tree supervision per image; 1-token readout."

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
VOLUNTEERS = 10
AUX = 5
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
    text = ("SDSS galaxy image. Question id: " + question + ".\n"
            "Ten Galaxy Zoo volunteers were asked '" + question.replace("-", " ") + "'"
            + (" (" + gloss + ")" if gloss else "") + ". Options:\n" + options
            + "\nFirst write the letters the ten volunteers chose, in the order they answered, separated by single "
            "spaces.")
    if question == api.FIRST_QUESTION:
        others = ", ".join(q for q in QUESTION_IDS if q != question)
        text += (" Then, for each later question that volunteers were asked about this galaxy, in the order "
                 + others + ", write one more line: the question id, a colon, and the letters (A, B, C ... in the "
                 "order of that question's answers) of five volunteers who were asked it.")
    else:
        text += " Write nothing else."
    return text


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
    starts with ten capital letters separated by single spaces. Each is the letter (A, B, C ... in the order of
    api.QUESTIONS[question]) of the answer whose interval of the cumulative vote shares (each share clipped to
    [0, 1] and divided by the question's sum, answers with zero share skipped) holds the position (u + j) / 10,
    j = 0 ... 9, written in the order j = (s + 3 t) mod 10 for t = 0 ... 9, with s = floor(10 v). u and v are
    frac(7919 * (sum over the galaxy's known fractions f_j of f_j * (j + 1.618...) + salt * 0.7548...)), salt =
    question index + 1 for u and question index + 41.5 for v. When the question is api.FIRST_QUESTION, further
    lines follow, one per other question in the order of api.QUESTIONS that volunteers were asked for this galaxy:
    "<question>: " and five letters for the positions (j + 0.5) / 5, j = 0 ... 4, in that order, separated by
    single spaces. A question nobody was asked for this galaxy (its fractions are None, or they sum to 0) gets no
    such line. Everything is a fixed arithmetic function of the arguments with no randomness, so the same
    arguments always give the same text. When the requested question cannot be read from the request, or nobody
    was asked it for this galaxy, the target is ten letters "A" and nothing more."""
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
    lines = [" ".join(letters)]
    if question == api.FIRST_QUESTION:
        for q in QUESTION_IDS:
            if q == question:
                continue
            s = shares_of(q, fractions)
            if s is None:
                continue
            lines.append(q + ": " + " ".join(LETTERS[pick(s, (j + 0.5) / AUX)] for j in range(AUX)))
    return "\n".join(lines)
