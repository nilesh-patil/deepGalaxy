"""One call per galaxy, greedy, with a compact reply and the vision encoder adapted as well.

Why:
 * The named ten-line format ("smooth-or-featured: smooth=80 featured-or-disk=15 artifact=5" ...) spends most of
   its ~250 target tokens on copying names. Every one of those tokens is trained on and generated. The reply here
   is ten numbered lines of percentages only ("1: 80 15 5"), in the order of api.QUESTIONS and of each question's
   answers, about 90 tokens. Training gradient goes mostly to the numbers, and decoding is cheaper.
 * The vision encoder (SigLIP) was never trained on faint SDSS galaxies, and with it frozen the LoRA can only
   re-read generic features. Here LoRA also covers the vision tower (train_vision). Images go in at longest edge 512
   (one 64-token image) to keep the cost of the vision backward pass down. Galaxies have no preferred orientation,
   hence arbitrary rotations as augmentation.

Read-out: numbered lines are read by their number (a line whose count of numbers is not the question's answer
count is not read); lines missed are then read by the standard parser. Percentages are turned into fractions,
each question is divided by its sum, and values are clipped. A place without a value stays without one."""

import math
import re

import dspy

from search import program_api as api

IDEA = ("Single greedy call, compact reply '<n>: N N N' (numbers only, ~3x fewer target tokens), vision tower "
        "LoRA-trained too at 512 px with arbitrary-rotation augmentation.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 512}}, 'train_vision': True, 'lora_rank': 32,
          'lr': 0.0003, 'augment': 'flip_rot', 'batch_size': 16}

ORDER = list(api.QUESTIONS)

INSTRUCTIONS = ("This is an SDSS galaxy image. Galaxy Zoo volunteers answered ten questions about it. Reply with "
                "ten lines, one per question in the order below. Each line: the question's number, a colon, then the "
                "whole-number percentage of volunteers who chose each of its answers, in the order listed, separated "
                "by spaces (a line adds up to 100).\n"
                + "\n".join(str(i) + ": " + q + " (" + " ".join(api.QUESTIONS[q]) + ")"
                            for i, q in enumerate(ORDER, 1)))


def read_compact(text):
    vals = [api.NO_VALUE] * api.N_VALUES
    if not isinstance(text, str) or not text.strip():
        return vals
    for line in text.splitlines():
        m = re.match(r"^\s*[^\w]{0,3}(\d{1,2})\s*[:.)]\s*(.*)$", line)
        if not m:
            continue
        idx = int(m.group(1)) - 1
        if not 0 <= idx < len(ORDER):
            continue
        q = ORDER[idx]
        sl = api.question_slice(q)
        if any(v is not None for v in vals[sl]):
            continue
        nums = re.findall(r"\d+(?:\.\d+)?", m.group(2))
        if len(nums) != len(api.QUESTIONS[q]):
            continue
        vals[sl] = [float(n) / 100.0 for n in nums]
    try:
        std = api.parse(text)
        if std and len(std) == api.N_VALUES:
            for q in ORDER:
                sl = api.question_slice(q)
                if all(v is None for v in vals[sl]):
                    vals[sl] = list(std[sl])
    except Exception:
        pass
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
        return api.result(api.clip(api.normalise(read_compact(text))))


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
    """Every request of this program asks for the compact ten-line reply, so the target is always ten lines
    "<i>: N N ...", i = 1..10 in the order of api.QUESTIONS. N is the volunteers' percentage for each answer, in the
    order of that question's answers, rounded half up to a whole number. A question nobody was asked for this
    galaxy (its fractions are None) gets equal shares: 100/k for each of its k answers, rounded. request_text is not
    needed (there is only one kind of request)."""
    lines = []
    for i, q in enumerate(ORDER, 1):
        nums = [str(int(math.floor(100.0 * s + 0.5))) for s in shares(q, fractions)]
        lines.append(str(i) + ": " + " ".join(nums))
    return "\n".join(lines)
