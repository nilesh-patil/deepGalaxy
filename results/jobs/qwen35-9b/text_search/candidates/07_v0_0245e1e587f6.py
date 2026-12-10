"""The cheapest text route: one greedy call per galaxy, with as many galaxies seen as the clock allows.

The only text-route file that trained (vision LoRA, 384 px, batch 4) took 191 steps over about 760 galaxies, and
it scored worse than its constant-answer score. That looks like undertraining, not a wrong format. This file goes
the other way on the config.
* 192 px (36 image tokens) on a frozen vision tower.
* An ultra-short reply: one letter per answer in tenths (A=0% ... K=100%), ten lines, no names, about 40 tokens.
* Rank 32, lr 4e-4, warmup 10, so the adapter moves fast in its few hundred steps.
* Batch 5 with gradient checkpointing: about 1,500 tokens per step, below the size known to fit.

Decoding is greedy and there is one call per galaxy, so scoring is quick. A line is read only when it has exactly
the question's number of letters, and letters become fractions. Each question is then divided by its sum and
clipped. A question whose line is not read stays without a value.
"""

import re
import string

import dspy

from search import program_api as api

IDEA = "Greedy single call, ultra-compact tenths-letter reply, throughput config (192px frozen vision, rank 32, lr 4e-4, batch 5 + checkpointing)."

CONFIG = {
    "image_size": 192,
    "lora_rank": 32,
    "lora_layers": "all",
    "lr": 4e-4,
    "batch_size": 5,
    "grad_accum": 1,
    "grad_checkpoint": True,
    "augment": "flip_rot90",
    "warmup_steps": 10,
}

LETTERS = string.ascii_uppercase
SCALE = ", ".join(LETTERS[i] + "=" + str(10 * i) + "%" for i in range(11))
LETTER = re.compile(r"(?<![A-Za-z])([A-K])(?![A-Za-z])")


def question_lines():
    return "\n".join(q + ": " + ", ".join(api.QUESTIONS[q]) for q in api.QUESTIONS)


INSTRUCTIONS = (
    "SDSS galaxy image. Galaxy Zoo volunteers answered ten questions about it. For each question give the share "
    "of its volunteers who chose each answer, in tenths, as one letter: " + SCALE + ". Reply with exactly ten "
    "lines, one per question in the order below, each holding one letter per answer in the order listed, "
    "separated by single spaces. Write nothing else.\n"
    + question_lines()
)


def read_reply(text):
    """The 30 values from the reply. Line i belongs to question i. It is read only when it holds exactly k
    letters; letter n means n tenths. Other questions stay without a value."""
    lines = [line for line in (text or "").splitlines() if line.strip()]
    found = {}
    for q, line in zip(api.QUESTIONS, lines):
        letters = LETTER.findall(line)
        if len(letters) == len(api.QUESTIONS[q]):
            found[q] = [LETTERS.index(c) * 10 / 100.0 for c in letters]
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        try:
            text = api.ask(self.predict, image)
        except Exception:
            text = ""
        return api.result(api.clip(api.normalise(read_reply(text or ""))))


def shares_of(question, fractions):
    k = len(api.QUESTIONS[question])
    vals = list(fractions[api.question_slice(question)])
    if any(v is None for v in vals):
        return [1.0 / k] * k
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    if total <= 0:
        return [1.0 / k] * k
    return [v / total for v in vals]


def target_reply(request_text, fractions):
    """The program has one kind of request. The target is ten lines in the order of api.QUESTIONS, each holding
    one capital letter per answer in the order of api.QUESTIONS[question], separated by single spaces. The letter
    is the answer's share of the question's volunteers (clipped and divided by the question's sum) rounded to the
    nearest tenth: A=0%, B=10%, ..., K=100%. For a question nobody was asked for this galaxy (its fractions are
    None, or they sum to 0) every answer gets an equal share 1/k, rounded the same way. request_text is not
    used."""
    return "\n".join(" ".join(LETTERS[int(10 * s + 0.5)] for s in shares_of(q, fractions))
                     for q in api.QUESTIONS)
