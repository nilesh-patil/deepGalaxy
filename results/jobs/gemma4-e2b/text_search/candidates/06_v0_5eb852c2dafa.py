"""One call per question, walking the question tree. Each request names one question with its answers as letters
(A, B, ...) and asks which answer a randomly picked volunteer clicked. The model's probabilities for the letters
(one forward pass, no written numbers) are the answer fractions (expected value over answer tokens), divided by
their sum per question and clipped. The walk follows every answer whose probability is above zero or unread.
Training target: one letter per request, the answer of the volunteer at a fixed position u in the galaxy's vote
shares, with u from a fixed FNV hash of the question and the galaxy's fractions. Over many galaxies these are draws
from the vote distribution, so cross-entropy pushes the letter probabilities toward the vote fractions. The earlier
run of this idea ran out of memory at batch 8 without checkpointing, so this one uses checkpointing, batch 4 and
grad_accum 2, with a shorter prompt."""

import re

import dspy

from search import program_api as api

IDEA = "Tree walk, letter-token probabilities per question, hash-sampled volunteer target; memory-safe config (checkpointing, batch 4)."

LETTERS = "ABCDEFGHIJ"

DESCRIBE = {
    "smooth-or-featured": "is the galaxy simply smooth and rounded, does it have features or a disk, or is it a "
                          "star or artifact?",
    "disk-edge-on": "could this be a disk viewed edge-on?",
    "has-spiral-arms": "is there any sign of a spiral arm pattern?",
    "bar": "is there a sign of a bar through the centre?",
    "bulge-size": "how prominent is the central bulge?",
    "how-rounded": "how rounded is it?",
    "bulge-shape": "does it have a bulge at its centre, and what shape?",
    "spiral-winding": "how tightly wound are the spiral arms?",
    "spiral-arm-count": "how many spiral arms are there?",
    "something-odd": "is there anything odd about it?",
}

QUESTION_MARK = re.compile(r"Question ([a-z][a-z0-9-]*):")


def options(question):
    return [LETTERS[i] for i in range(len(api.QUESTIONS[question]))]


def instructions(question):
    listed = "\n".join(f"{LETTERS[i]} = {a}" for i, a in enumerate(api.QUESTIONS[question]))
    return ("Galaxy Zoo image of an SDSS galaxy. Pick one volunteer at random among those asked the question below "
            "and say which answer they clicked.\n"
            f"Question {question}: {DESCRIBE.get(question, question)}\n" + listed
            + "\nReply with the letter only.")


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


CONFIG = {'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0003, 'batch_size': 4,
          'grad_accum': 2, 'grad_checkpoint': True, 'augment': 'flip_rot90', 'warmup_steps': 20}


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
    (answers in api.QUESTIONS order, cumulative shares), where u in (0, 1) is a fixed FNV-1a hash of the question
    name and the galaxy's 30 fractions written to four decimals. A question nobody was asked for this galaxy (its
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
