"""Ten calls per galaxy, one per question, always all ten. Each request names one question with its answers as
letters and asks which answer one randomly picked volunteer clicked. The letter probabilities (expected value over
answer tokens) are the fractions, divided by their sum per question and clipped.

Why: in training, the stand-in model answers the tree walk of the earlier letter runs with the sampled letter, so
the walk follows only that volunteer's branch. That gave about 4 pairs per galaxy: deep questions (bar, spiral
winding, arm count, bulge shape) were trained only on the galaxies whose sampled path reached them. Yet they are
scored on every galaxy where anyone was asked, and every scored cell weighs the same. When scoring, the walk visited
nearly every question anyway, since every probability is above zero. Asking all ten fixes the training mix, and
every question is trained on every galaxy. The scoring cost is the same, about 3,000 calls.

Training target: the hash-sampled volunteer's letter, as before. A question nobody was asked about a galaxy has no
shares; its target is drawn from equal shares. Those cells are not scored.

The config is the best run's: 256 px, no checkpointing, attention LoRA, lr 6e-4. Only the training mix changes."""

import re

import dspy

from search import program_api as api

IDEA = "All ten letter-probability questions on every galaxy (no walk): deep questions trained on every galaxy; fast 256 px config."

LETTERS = "ABCDEFGHIJ"

DESCRIBE = {
    "smooth-or-featured": "smooth, featured/disk, or star/artifact?",
    "disk-edge-on": "edge-on disk?",
    "has-spiral-arms": "spiral arms?",
    "bar": "central bar?",
    "bulge-size": "bulge prominence?",
    "how-rounded": "how rounded?",
    "bulge-shape": "bulge shape?",
    "spiral-winding": "arm winding?",
    "spiral-arm-count": "number of arms?",
    "something-odd": "anything odd?",
}

QUESTION_MARK = re.compile(r"Question ([a-z][a-z0-9-]*):")


def options(question):
    return [LETTERS[i] for i in range(len(api.QUESTIONS[question]))]


def instructions(question):
    listed = "\n".join(f"{LETTERS[i]} = {a}" for i, a in enumerate(api.QUESTIONS[question]))
    return ("Galaxy Zoo galaxy. One random volunteer's answer:\n"
            f"Question {question}: {DESCRIBE.get(question, question)}\n" + listed + "\nLetter only.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        opts = options(question)
        try:
            probs = api.ask_probabilities(self.ask[question], image, opts, max_tokens=2)
        except Exception:
            return [api.NO_VALUE] * len(opts)
        out = []
        for o in opts:
            p = probs.get(o) if isinstance(probs, dict) else None
            out.append(float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else api.NO_VALUE)
        return out

    def forward(self, image):
        found = {q: self.read(q, image) for q in api.QUESTIONS}
        return api.result(api.clip(api.normalise(api.values(found))))


CONFIG = {'image_size': 256, 'lora_rank': 16, 'lora_layers': 'attn', 'train_vision': False, 'lr': 0.0006,
          'batch_size': 2, 'grad_accum': 4, 'grad_checkpoint': False, 'augment': 'flip_rot90', 'warmup_steps': 20}


def fnv(text):
    h = 2166136261
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 16777619) % 4294967296
    return h


def shares(question, fractions):
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """Every request asks about one question (named in the line 'Question <name>:') and is answered by one letter.
    The letter is that of the answer of the volunteer at position u in the galaxy's vote shares for that question
    (answers in api.QUESTIONS order, cumulative shares). u in (0, 1) is a fixed FNV-1a hash of the question name
    and the galaxy's 30 fractions written to four decimals. A question nobody was asked for this galaxy (its
    fractions are None) uses equal shares, so the letter is the one u falls on with every answer equally wide."""
    m = QUESTION_MARK.search(request_text or "")
    question = m.group(1) if m and m.group(1) in api.QUESTIONS else api.FIRST_QUESTION
    key = question + "|" + ",".join("-" if v is None else f"{v:.4f}" for v in fractions)
    u = (fnv(key) + 0.5) / 4294967296
    cumulative = 0.0
    picked = len(api.QUESTIONS[question]) - 1
    for i, s in enumerate(shares(question, fractions)):
        cumulative += s
        if u < cumulative:
            picked = i
            break
    return LETTERS[picked]
