"""One call per question (all ten asked). Each request is a short lettered multiple choice of the question's
answers; the model replies with the single capital letter of one randomly picked volunteer's answer. The
question's values are the model's first-token probabilities over its answer letters, divided by their sum and
clipped. The training target is one volunteer's answer drawn in the volunteers' shares, the draw a fixed hash of
the question and the fractions. Cross-entropy on such draws is minimised exactly when the letter probabilities
equal the vote fractions, so the readout is trained to be calibrated with no grid quantisation.

This target was never scored: its earlier version ran out of memory at batch 8. Every scored run so far sat
at its constant answer with lr at most 5e-4 over about 1300 steps. This one uses lr 1e-3 with a 60-step warmup
so the adapter can move past the marginal in 1200 s. The request is very short (about 60 text tokens) and the
image 224 px, so batch 4 with accumulation 2 fits easily and many galaxies pass."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Per-question one-volunteer letter (calibrated CE, first-token probabilities = shares), very short requests, 224 px, high step size lr 1e-3 with warmup 60."

CONFIG = {'image_size': 224, 'lr': 0.001, 'batch_size': 4, 'grad_accum': 2, 'warmup_steps': 60,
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
    lines = [f"SDSS galaxy image. Galaxy Zoo volunteers were asked; they often disagree. Question: {question}. "
             f"{HINTS[question]}"]
    if PARENTS.get(question):
        lines.append("Asked only after " + " or ".join(f"{q}={a}" for q, a in PARENTS[question]) + ".")
    lines.append(" ".join(f"{letter}) {answer}" for letter, answer in zip(LETTERS, answers)))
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
    """A request about one question (told by its text "Question: <name>.") gets one capital letter: the answer
    of one volunteer drawn in the volunteers' shares for this galaxy, using u = a fixed hash of the question name
    and the galaxy's fractions written out, so the same arguments always give the same letter and over many
    galaxies the letters come out in the volunteers' proportions. For a question nobody was asked for this
    galaxy (fractions None) the letter is drawn the same way from equal shares (1/k each). A request of no known
    question gets the ten lines "<question>: <answer>=N ..." (whole percentages, equal shares where nobody was
    asked)."""
    m = QUESTION_RE.search(request_text)
    if m is None or m.group(1) not in api.QUESTIONS:
        return ten_lines(fractions)
    q = m.group(1)
    shares = question_shares(q, fractions)
    key = q + "|" + repr([None if v is None else round(v, 6) for v in fractions])
    return LETTERS[draw(shares, fixed_offset(key))]
