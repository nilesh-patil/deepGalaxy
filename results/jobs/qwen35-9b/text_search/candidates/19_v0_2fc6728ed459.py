"""Each question is asked twice: once with its options lettered in their usual order, once with the letters
reversed. The values are the plain mean of the two first-letter probability readouts.

Why. The first-letter readout learns a categorical distribution over letters. Part of its error is bias tied to
the letters themselves: "A" is the most frequent letter in the training targets, and the base model favours
early letters. Asking with the letters reversed moves each answer to another letter, so that bias enters the two
calls with opposite signs. The two requests also differ in text and in which hashed volunteers their targets
list, so their errors are partly independent, and the plain mean averages them out. In training, each image
gives the adapter both views of every question it walks.

Cost. Twice the calls, so the images are 320 px (100 tokens) with vision LoRA. 288 px scored 3,000 calls in 333 s,
so about 6,000 calls here should take about 750 s. Training uses batch 6 with gradient checkpointing and the best
file's learning rate (2e-4, warmup 10).

Readout. Each call has max_tokens=1. Its letter probabilities are mapped back to the answers, in the order of
api.QUESTIONS, and divided by the question's sum. The two calls are averaged place by place by api.mean, and the
result is clipped. An answer with an option probability above zero in either call opens its follow-ups. A place
neither call gave stays without a value.
"""

import re
import string

import dspy

from search import program_api as api

IDEA = "Per question, two first-letter readouts (options lettered forward and reversed), plain mean of both: cancels letter bias and averages two views; ten-volunteer targets, 320px vision LoRA, lr 2e-4."

CONFIG = {
    "image_size": 320,
    "train_vision": True,
    "lora_rank": 16,
    "lora_layers": "all",
    "lr": 2e-4,
    "batch_size": 6,
    "grad_accum": 1,
    "grad_checkpoint": True,
    "augment": "flip_rot90",
    "warmup_steps": 10,
}

LETTERS = string.ascii_uppercase
VOLUNTEERS = 10
ORDERS = ("forward", "reversed")
QUESTION_IDS = tuple(api.QUESTIONS)
QID = re.compile(r"Question id: ([A-Za-z0-9_-]+)")
OID = re.compile(r"Letter order: (forward|reversed)")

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


def letter_of(answer_index, k, order):
    """The letter that stands for answer i (in the order of api.QUESTIONS) under the given letter order."""
    return LETTERS[answer_index if order == "forward" else k - 1 - answer_index]


def instructions(question, order):
    answers = api.QUESTIONS[question]
    k = len(answers)
    listed = sorted(range(k), key=lambda i: letter_of(i, k, order))
    options = "\n".join(letter_of(i, k, order) + ": " + answers[i] for i in listed)
    gloss = GLOSS.get(question, "")
    return ("SDSS galaxy image. Question id: " + question + ". Letter order: " + order + ".\n"
            "Ten Galaxy Zoo volunteers were asked '" + question.replace("-", " ") + "'"
            + (" (" + gloss + ")" if gloss else "") + ". Options:\n" + options
            + "\nWrite the letters the ten volunteers chose, in the order they answered, separated by single "
            "spaces, and nothing else.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q + "|" + o: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, o)))
                    for q in api.QUESTIONS for o in ORDERS}

    def read(self, question, order, image):
        """The answers' first-letter probabilities in the order of api.QUESTIONS[question]."""
        k = len(api.QUESTIONS[question])
        letters = [letter_of(i, k, order) for i in range(k)]
        try:
            probs = api.ask_probabilities(self.ask[question + "|" + order], image, sorted(letters), max_tokens=1)
        except Exception:
            probs = None
        if not isinstance(probs, dict):
            return [api.NO_VALUE] * k
        vals = []
        for c in letters:
            p = probs.get(c)
            try:
                vals.append(api.NO_VALUE if p is None else float(p))
            except Exception:
                vals.append(api.NO_VALUE)
        return vals

    def forward(self, image):
        found = {o: {} for o in ORDERS}
        todo, asked = [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            for o in ORDERS:
                found[o][q] = self.read(q, o, image)
            for i, a in enumerate(api.QUESTIONS[q]):
                opened = any(found[o][q][i] is None or found[o][q][i] > 0 for o in ORDERS)
                if opened:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        lists = [api.normalise(api.values(found[o])) for o in ORDERS]
        return api.result(api.clip(api.mean(lists)))


def request_of(request_text):
    m = QID.search(request_text or "")
    question = m.group(1) if m and m.group(1) in api.QUESTIONS else None
    n = OID.search(request_text or "")
    order = n.group(1) if n else "forward"
    return question, order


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
    """Every request names one question ("Question id: <question>") and a letter order ("Letter order: forward" or
    "reversed"; forward when not found).

    The target is ten capital letters separated by single spaces. Each letter stands for the answer whose interval
    of the cumulative vote shares holds the position (u + j) / 10, j = 0 ... 9. The shares are each clipped to
    [0, 1] and divided by the question's sum, and answers with zero share are skipped. Answer i (in the order of
    api.QUESTIONS[question]) is written as letter i under the forward order and as letter k - 1 - i under the
    reversed order, k being the number of answers. The letters are written in the order j = (s + 3 t) mod 10 for
    t = 0 ... 9, with s = floor(10 v). u and v are frac(7919 * (sum over the galaxy's known fractions f_j of
    f_j * (j + 1.618...) + salt * 0.7548...)), with salt = question index + 1 (+ 20 for the reversed order) for u
    and question index + 41.5 (+ 20 for the reversed order) for v. These are fixed arithmetic functions of the
    arguments with no randomness, so the same arguments always give the same text.

    When the question cannot be read from the request, or nobody was asked it for this galaxy (its fractions are
    None) or its shares sum to 0, the target is ten letters "A"."""
    question, order = request_of(request_text)
    shares = shares_of(question, fractions) if question is not None else None
    if shares is None:
        return " ".join(LETTERS[0] for _ in range(VOLUNTEERS))
    k = len(shares)
    qi = QUESTION_IDS.index(question)
    extra = 0 if order == "forward" else 20
    u = position(fractions, qi + 1 + extra)
    start = int(VOLUNTEERS * position(fractions, qi + 41.5 + extra)) % VOLUNTEERS
    letters = []
    for t in range(VOLUNTEERS):
        j = (start + 3 * t) % VOLUNTEERS
        letters.append(letter_of(pick(shares, (u + j) / VOLUNTEERS), k, order))
    return " ".join(letters)
