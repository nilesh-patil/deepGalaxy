"""One call per question, walking the question tree. Each request names one question with its answers as letters
and asks which answer one randomly picked volunteer clicked. The letter probabilities (expected value over answer
tokens) are the fractions, divided by their sum per question and clipped. The training target is the hash-sampled
volunteer's letter.

Why: the best run (0.2677) used a small attention-only rank-16 adapter. Mapping faint image structure to vote shares
may need the MLP layers too, where much of a language model's feature mixing happens. The earlier all-layer runs
used gradient checkpointing at full resolution and trained only about 1,000 steps, so they do not answer this.
This file keeps the fast settings (256 px, no checkpointing, batch 2, effective batch 8) and adapts every layer at
rank 32 with lr 4e-4. The augmentation is arbitrary rotations and flips, since votes do not depend on orientation
and the extra variety suits the larger adapter. The vision tower stays frozen, since the run that trained it did no
better."""

import re

import dspy

from search import program_api as api

IDEA = "Letter-probability tree walk with a rank-32 all-layer adapter at the fast 256 px / no-checkpoint speed, arbitrary-rotation augmentation."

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


CONFIG = {'image_size': 256, 'lora_rank': 32, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0004,
          'batch_size': 2, 'grad_accum': 4, 'grad_checkpoint': False, 'augment': 'flip_rot', 'warmup_steps': 30}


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
