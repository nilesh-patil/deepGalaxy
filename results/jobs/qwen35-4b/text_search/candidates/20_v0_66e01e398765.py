"""One call per question (all ten asked). Each request is a short lettered multiple choice of the question's
answers, plus one more letter meaning "not asked" (no volunteer's earlier answer led to this question). The model
replies with the letter of one randomly picked volunteer's answer.

Readout. The question's values are the model's first-token probabilities over the answer letters only, divided by
their sum and clipped. The "not asked" letter is not read, so its mass divides out.

Target. One volunteer's answer, drawn in the volunteers' shares by a fixed hash of the question and the fractions.
Cross-entropy on such draws is minimised when the letter probabilities equal the vote shares. The readout is then
calibrated in expectation: no grid quantisation and no mode bias. A question nobody was asked for this galaxy gets
the "not asked" letter, not a uniform draw. Uniform draws pull the answer letters of asked galaxies toward 1/k.
That is a likely cause of the constant-answer scores sitting far above the 0.279 of the mean vote fractions
(1a848f8706f2's constant was 0.313).

This target was only scored at 224 px with lr 1e-3. Here the image is native size (the setting with the largest
per-question gap so far), lr 3e-4, and batch 2 x 4 with gradient checkpointing (known to fit)."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Calibrated one-volunteer letter (CE at the vote shares) with a 'not asked' letter for unasked questions, renormalised away at readout; native size, lr 3e-4."

CONFIG = {'image_size': None, 'lora_rank': 32, 'lr': 0.0003, 'batch_size': 2, 'grad_accum': 4,
          'grad_checkpoint': True, 'warmup_steps': 30, 'augment': 'flip_rot90'}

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


def not_asked_letter(question):
    return LETTERS[len(api.QUESTIONS[question])]


def instructions(question):
    answers = api.QUESTIONS[question]
    lines = [f"SDSS galaxy image. Galaxy Zoo volunteers were asked; they often disagree. Question: {question}. "
             f"{HINTS[question]}"]
    if PARENTS.get(question):
        lines.append("Asked only after " + " or ".join(f"{q}={a}" for q, a in PARENTS[question]) + ".")
    lines.append(" ".join(f"{letter}) {answer}" for letter, answer in zip(LETTERS, answers)))
    lines.append(not_asked_letter(question) + ") not asked (no volunteer's earlier answer led to this question)")
    lines.append("Reply with only the letter of the answer of one volunteer picked at random.")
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
    (fractions None); equal shares when they sum to 0."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return None
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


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


def draw(shares, u):
    total = 0.0
    for i, s in enumerate(shares):
        total += s
        if u < total:
            return i
    return len(shares) - 1


def target_reply(request_text, fractions):
    """A request about one question (told by its text "Question: <name>.") gets one capital letter. If volunteers
    were asked the question for this galaxy, it is the answer of one volunteer drawn in their shares, using
    u = a fixed hash of the question name and the galaxy's fractions written out. So the same arguments always
    give the same letter, and over many galaxies the letters come out in the volunteers' proportions. If nobody
    was asked it (fractions None), it is the "not asked" letter, the letter right after the question's answer
    letters. A request of no known question gets the ten lines "<question>: <answer>=N ..." (whole percentages,
    equal shares where nobody was asked)."""
    m = QUESTION_RE.search(request_text)
    if m is None or m.group(1) not in api.QUESTIONS:
        return ten_lines(fractions)
    q = m.group(1)
    shares = question_shares(q, fractions)
    if shares is None:
        return not_asked_letter(q)
    key = q + "|" + repr([None if v is None else round(v, 6) for v in fractions])
    return LETTERS[draw(shares, fixed_offset(key))]
