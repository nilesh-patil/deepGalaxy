"""One call per galaxy whose reply is ten short lines, "A 810", one digit per answer: the share of volunteers in
ninths (digit d = 100*d/9 percent). The read-out is the plain mean of six sampled replies of that one request.

Why:
 * The compact numbered reply (129d2f3a7703) still spends about 90 target tokens per galaxy. One digit per answer
   is 30 digits plus 10 labels and 10 newlines, about half that. The loss then falls almost entirely on the
   numbers, and sampling several replies becomes affordable inside the scoring budget. The ninths' rounding error
   (at most 1/18) is small next to the model's own error.
 * The target digits are rounded with a fixed dither: floor(9*share + u), u in [0, 1) a fixed hash of (question,
   answer, the galaxy's fractions). Across galaxies the expected digit is then exactly 9*share. Plain rounding
   would bias it. A cross-entropy model's sampled digits come from its learned distribution, so the mean of
   sampled replies estimates the conditional mean share, which is what RMSE rewards. Greedy decoding would give
   the mode instead.
 * The vision tower is LoRA-trained too, at 512 px (one 64-token image), with arbitrary rotations.

Read-out: each reply is read line by line (a line whose digit count is not its question's answer count is not
read). Each digit is turned into a percentage (100*d/9) and then a fraction, and each question is divided by its
sum. The replies are averaged place by place (api.mean) and clipped. A place no reply gave stays without one."""

import math
import re

import dspy

from search import program_api as api

IDEA = ("Single call, reply = 10 lines of one digit per answer (share in ninths, ~40 tokens), dithered digit targets "
        "so the sampled mean is unbiased; read-out = plain mean of 6 sampled replies (T=1); vision tower trained.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 512}}, 'train_vision': True, 'lora_rank': 32,
          'lr': 0.0004, 'augment': 'flip_rot', 'batch_size': 16, 'warmup_steps': 30}

N_SAMPLES = 6
TEMPERATURE = 1.0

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
            texts = list(api.ask_samples(self.predict, image, n=N_SAMPLES, temperature=TEMPERATURE))
        except Exception:
            texts = []
        if not texts:
            try:
                texts = [api.ask(self.predict, image)]
            except Exception:
                texts = []
        replies = [api.normalise(read_digits(t)) for t in texts if isinstance(t, str)]
        if not replies:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.mean(replies)))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = list(fractions)[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, float(v))) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def dither(tag, fractions):
    """A fixed number in [0, 1) computed from `tag` and the fractions (FNV-1a hash plus a final mix); the same
    arguments always give the same number."""
    text = tag + "|" + ",".join("-" if v is None else format(float(v), ".6f") for v in list(fractions))
    h = 2166136261
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 16777619) % 4294967296
    h ^= h >> 16
    h = (h * 73244475) % 4294967296
    h ^= h >> 16
    return (h + 0.5) / 4294967296.0


def target_reply(request_text, fractions):
    """Every request of this program asks for the compact reply, so the target is always ten lines "<L> <digits>",
    L = A..J in the order of api.QUESTIONS, one digit per answer in the order of that question's answers. The digit
    is floor(9*share + u), at most 9, where share is the volunteers' share of the answer and u in [0, 1) is a fixed
    hash of (question, answer, the galaxy's 30 fractions). Over galaxies the expected digit is exactly 9*share. A
    question nobody was asked for this galaxy (its fractions are None) uses equal shares 1/k for its k answers,
    under the same rule. request_text is not needed (there is only one kind of request)."""
    lines = []
    for i, q in enumerate(ORDER):
        digits = ""
        for a, s in zip(api.QUESTIONS[q], shares(q, fractions)):
            d = int(math.floor(9.0 * s + dither(q + "|" + a, fractions)))
            digits += str(min(9, max(0, d)))
        lines.append(LABELS[i] + " " + digits)
    return "\n".join(lines)
