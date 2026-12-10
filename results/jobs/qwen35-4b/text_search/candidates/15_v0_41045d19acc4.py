"""One call per question (all ten asked). Each request is a short lettered multiple choice of the question's
answers. The model replies with the letter of the answer most volunteers chose. The question's values are the
model's first-token probabilities over its answer letters, divided by their sum and clipped.

The target is deterministic: the majority answer of the volunteers. That makes it a plain classification label,
the least noisy target per training pair, unlike the one-volunteer draws and dithered grid splits that all
stayed at their constant answer. The letter probabilities then estimate how likely each answer is to win, which
follows the vote shares closely. A question nobody was asked gets a hashed choice among its answers, so unasked
questions add no bias toward the first letter. Short requests at 224 px, batch 4 with accumulation 2 (the
setting known to fit), lr 5e-4."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Per-question majority-answer letter (deterministic class target, least noise), first-token probability readout; 224 px, batch 4, rank 32, lr 5e-4."

CONFIG = {'image_size': 224, 'lora_rank': 32, 'lr': 0.0005, 'batch_size': 4, 'grad_accum': 2, 'warmup_steps': 40,
          'augment': 'flip_rot90'}

LETTERS = string.ascii_uppercase
QUESTION_RE = re.compile(r"Question: ([a-z-]+)\.")
MASK = 0xFFFFFFFF

PARENTS = {}
for parent_answer, follow_ups in api.FOLLOW_UP.items():
    for follow_up in follow_ups:
        PARENTS.setdefault(follow_up, []).append(parent_answer)

HINTS = {
    "smooth-or-featured": "Smooth and round, featured or a disk, or a star/artifact?",
    "disk-edge-on": "Is it a disk seen edge-on?",
    "has-spiral-arms": "Any spiral arms?",
    "bar": "A bar through the centre?",
    "bulge-size": "How prominent is the central bulge?",
    "something-odd": "Anything odd (ring, lens, merger, dust lane, irregular)?",
    "how-rounded": "How rounded: completely, in between, or cigar-shaped?",
    "bulge-shape": "Shape of the bulge of the edge-on disk?",
    "spiral-winding": "How tightly wound are the arms?",
    "spiral-arm-count": "How many spiral arms?",
}


def instructions(question):
    answers = api.QUESTIONS[question]
    lines = [f"SDSS galaxy image. Galaxy Zoo volunteers were asked. Question: {question}. {HINTS[question]}"]
    if PARENTS.get(question):
        lines.append("Asked only after " + " or ".join(f"{q}={a}" for q, a in PARENTS[question]) + ".")
    lines.append(" ".join(f"{letter}) {answer}" for letter, answer in zip(LETTERS, answers)))
    lines.append("Reply with only the letter of the answer most volunteers chose.")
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
    """The volunteers' shares of one question (clipped, divided by their sum); None when nobody was asked it
    (fractions None) or the shares sum to 0."""
    values = fractions[api.question_slice(question)]
    if any(v is None for v in values):
        return None
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else None


def ten_lines(fractions):
    out = []
    for q, answers in api.QUESTIONS.items():
        shares = question_shares(q, fractions)
        if shares is None:
            shares = [1.0 / len(answers)] * len(answers)
        out.append(q + ": " + " ".join(a + "=" + str(int(round(100 * s))) for a, s in zip(answers, shares)))
    return "\n".join(out)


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


def target_reply(request_text, fractions):
    """A request about one question (told by its text "Question: <name>.") gets one capital letter: the answer
    with the largest volunteer share for this galaxy (ties go to the earlier answer). For a question nobody was
    asked for this galaxy (fractions None) the letter is one of its k answers chosen by a fixed hash of the
    question name and the galaxy's fractions written out (index floor(k * u), u in [0, 1)), the same on every
    call. A request of no known question gets the ten lines "<question>: <answer>=N ..." (whole percentages,
    equal shares where nobody was asked)."""
    m = QUESTION_RE.search(request_text)
    if m is None or m.group(1) not in api.QUESTIONS:
        return ten_lines(fractions)
    q = m.group(1)
    k = len(api.QUESTIONS[q])
    shares = question_shares(q, fractions)
    if shares is None:
        u = fixed_offset(q + "|" + repr([None if v is None else round(v, 6) for v in fractions]))
        return LETTERS[min(k - 1, int(k * u))]
    best = 0
    for j in range(1, k):
        if shares[j] > shares[best]:
            best = j
    return LETTERS[best]
