"""One greedy call per galaxy with the galaxy seen at high resolution, and a short reply (ten lettered lines of one
digit per answer, in ninths).

Why: at longest edge 512 the whole 424 px SDSS cutout becomes one 64-token image (an 8x8 grid). The galaxy, which
fills the central third or so of the cutout, then lands on only a few tokens, too few to see bars, arm counts or
bulge sizes. At longest edge 1536 the image processor splits the image into a 3x3 grid of 512 px tiles plus a
global view. The centre tile covers the central third of the cutout, the galaxy itself, at three times the scale,
with 64 tokens of its own. The processor can't crop; this is the closest it comes to a zoomed centre crop. Every
other candidate stays at 512 px, so this one tests resolution.

The cost is about 640 image tokens per request. Training therefore keeps the vision tower frozen (no vision backward
pass) and uses gradient checkpointing at batch 8, to stay well inside 24 GB; the earlier 1024 px run with example
images ran out of memory at about twice this length. The reply is kept short (about 40 tokens) and there is
exactly one greedy call per galaxy, so scoring stays cheap despite the longer prefill.

Target digits are round-half-up of 9*share (greedy decoding reads the mode, so no dither here).

Read-out: lines are read by their letter (a line whose digit count is not its question's answer count is not
read). Each digit is turned into a percentage (100*d/9) and then a fraction, each question is divided by its sum,
and values are clipped. A place without a value stays without one."""

import math
import re

import dspy

from search import program_api as api

IDEA = ("High resolution: longest edge 1536 so the processor's 3x3 tiling gives a zoomed centre tile on the galaxy; "
        "one greedy call, reply = 10 lines of one digit per answer (ninths); LM LoRA, grad checkpointing.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 1536}}, 'lora_rank': 16, 'lr': 0.0004, 'batch_size': 8,
          'grad_checkpoint': True, 'warmup_steps': 20, 'augment': 'flip_rot90'}

ORDER = list(api.QUESTIONS)
LABELS = "ABCDEFGHIJ"

INSTRUCTIONS = ("This is an SDSS galaxy image. Galaxy Zoo volunteers answered ten questions about it. Reply with ten "
                "lines, one per question below, in this order. Each line: the question's letter, a space, then one "
                "digit per answer in the order listed: the share of volunteers who chose that answer, in ninths "
                "(0 = nobody, 9 = everybody).\n"
                + "\n".join(LABELS[i] + ": " + q + " (" + ", ".join(api.QUESTIONS[q]) + ")"
                            for i, q in enumerate(ORDER)))

LINE = re.compile(r"^\s*[^A-Za-z0-9]{0,3}([A-J])\s*[:.)=\-]?\s*([0-9][0-9 ]*)\s*$")


def percent_of(digit):
    """The percentage a written digit stands for, as the instruction states it: 100*d/9."""
    return 100.0 * int(digit) / 9.0


def read_digits(text):
    vals = [api.NO_VALUE] * api.N_VALUES
    if not isinstance(text, str) or not text.strip():
        return vals
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        idx = LABELS.index(m.group(1))
        if idx >= len(ORDER):
            continue
        q = ORDER[idx]
        sl = api.question_slice(q)
        if any(v is not None for v in vals[sl]):
            continue
        digits = m.group(2).replace(" ", "")
        if len(digits) != len(api.QUESTIONS[q]):
            continue
        vals[sl] = [percent_of(d) / 100.0 for d in digits]
    return vals


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        try:
            text = api.ask(self.predict, image)
        except Exception:
            text = ""
        return api.result(api.clip(api.normalise(read_digits(text))))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = list(fractions)[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, float(v))) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """Every request of this program asks for the compact reply, so the target is always ten lines "<L> <digits>",
    L = A..J in the order of api.QUESTIONS, one digit per answer in the order of that question's answers: the
    volunteers' share times 9, rounded half up (0 = nobody, 9 = everybody). A question nobody was asked for this
    galaxy (its fractions are None) gets equal shares, i.e. the digit round(9/k) for each of its k answers.
    request_text is not needed (there is only one kind of request)."""
    lines = []
    for i, q in enumerate(ORDER):
        digits = "".join(str(min(9, max(0, int(math.floor(9.0 * s + 0.5))))) for s in shares(q, fractions))
        lines.append(LABELS[i] + " " + digits)
    return "\n".join(lines)
