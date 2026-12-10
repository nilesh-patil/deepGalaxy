"""One call per question (all ten asked). Each request is a short lettered multiple choice; the model replies
with the letters of the answers of four volunteers picked at random, separated by spaces. The values of a
question are the model's probabilities for the first written letter, divided by their sum and clipped. The
training target writes four independent draws in the volunteers' proportions, so every pair carries several
draws of gradient on the image. Every earlier candidate hugged its constant-answer score, which suggests the
frozen vision features of a small SDSS image do not separate the morphology the volunteers saw. Here the LoRA also
reaches the vision tower (train_vision) at 384 px, which keeps more of the small central galaxy. Rank 32,
lr 3e-4 and gradient checkpointing keep memory within the L4."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Per-question letters of four drawn volunteers, first-letter probability readout, with the vision tower adapted too (train_vision) at 384 px, grad checkpointing."

CONFIG = {'image_size': 384, 'train_vision': True, 'lora_rank': 32, 'lr': 0.0003, 'batch_size': 4, 'grad_accum': 2,
          'grad_checkpoint': True, 'augment': 'flip_rot90'}

LETTERS = string.ascii_uppercase
N_DRAWS = 4
QUESTION_RE = re.compile(r"Question: ([a-z-]+)\.")
MASK = 0xFFFFFFFF

PARENTS = {}
for parent_answer, follow_ups in api.FOLLOW_UP.items():
    for follow_up in follow_ups:
        PARENTS.setdefault(follow_up, []).append(parent_answer)

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk or features, does it show features or a disk, or is the image a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on (a thin line or flat ellipse seen from the side)?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar (a straight elongated feature) through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd (a ring, lens, disturbance, dust lane, irregular shape, merger, overlapping object)?",
    "how-rounded": "How rounded is the galaxy: completely round, in between, or cigar-shaped?",
    "bulge-shape": "Seen edge-on, does the galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def instructions(question):
    answers = api.QUESTIONS[question]
    lines = [
        "This is a colour image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers looking at "
        "this image were asked a question about it; they often disagree.",
        f"Question: {question}. " + HINTS.get(question, question.replace("-", " ") + "?"),
    ]
    if PARENTS.get(question):
        reached = " or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        lines.append(f"It was asked only of volunteers who had answered {reached}.")
    for letter, answer in zip(LETTERS, answers):
        lines.append(f"{letter}) {answer}")
    lines.append("Think of four volunteers picked at random. Reply with only the capital letters of their four "
                 "answers, separated by spaces, nothing else.")
    return "\n".join(lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q, answers in api.QUESTIONS.items():
            letters = list(LETTERS[:len(answers)])
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=2)
            found[q] = [probs.get(letter) for letter in letters]
        return api.result(api.clip(api.normalise(api.values(found))))


def question_shares(question, fractions):
    """The volunteers' shares of one question (clipped, divided by their sum); equal shares when nobody was
    asked it (fractions None) or the shares sum to 0."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def ten_lines(fractions):
    return "\n".join(q + ": " + " ".join(a + "=" + str(int(round(100 * s)))
                                         for a, s in zip(answers, question_shares(q, fractions)))
                     for q, answers in api.QUESTIONS.items())


def fixed_offset(text):
    """A number in [0, 1) that is a fixed function of ``text``: the 32-bit FNV-1a hash of its UTF-8 bytes,
    passed through the murmur3 32-bit finaliser, divided by 2**32."""
    h = 2166136261
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & MASK
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & MASK
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & MASK
    h ^= h >> 16
    return h / 4294967296.0


def draw(shares, u):
    total = 0.0
    for i, s in enumerate(shares):
        total += s
        if u < total:
            return i
    return len(shares) - 1


def target_reply(request_text, fractions):
    """A request about one question (told by its line "Question: <name>.") gets four capital letters separated
    by single spaces: the answers of four volunteers, each drawn independently in the volunteers' shares for this
    galaxy. Draw i uses u = a fixed hash of i, the question name and the galaxy's fractions written out, so the
    same arguments always give the same text. For a question nobody was asked for this galaxy (fractions None)
    the four letters are drawn the same way from equal shares (1/k each). A request of no known question gets
    the ten lines "<question>: <answer>=N ..." (whole percentages, equal shares where nobody was asked)."""
    m = QUESTION_RE.search(request_text)
    if m is None or m.group(1) not in api.QUESTIONS:
        return ten_lines(fractions)
    q = m.group(1)
    shares = question_shares(q, fractions)
    key = q + "|" + repr([None if v is None else round(v, 6) for v in fractions])
    return " ".join(LETTERS[draw(shares, fixed_offset(str(i) + "|" + key))] for i in range(N_DRAWS))
