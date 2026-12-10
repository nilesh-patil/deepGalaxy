"""One call per galaxy, trained on the full vote split, read as the mean of the trained reply distribution.

The earlier sampled-mean file ran out of GPU memory: batch 8, no checkpointing, and about 3,000 tokens per step.
This one keeps its idea and changes three things.
* The reply is very short. It has ten lines and one letter per answer, separated by spaces. The letter states
  the answer's share in tenths (A=0%, B=10%, ..., K=100%), and there are no question names. That is about 40
  tokens instead of about 120, so three samples fit the scoring clock and training sees more galaxies.
* 256 px images (64 tokens), batch 5, gradient checkpointing: about 1,600 tokens per step.
* Cross-entropy on the rounded shares makes the adapter's letter distribution an estimate of the shares. The
  plain mean of three temperature-1 samples approximates its expected value, which RMSE rewards, where greedy
  would give its mode.

Each sample is parsed (a line is read only when it has exactly the question's number of letters, and letters
become fractions). Each question is divided by its sum, the samples are averaged place by place over the samples
that have a value there, and the result is clipped. A question no sample read stays without a value.
"""

import re
import string

import dspy

from search import program_api as api

IDEA = "Single call, ultra-compact reply (one tenths letter per answer, ~40 tokens), plain mean of 3 temperature-1 samples; memory-safe config (256px, batch 5, grad checkpointing)."

CONFIG = {
    "image_size": 256,
    "lora_rank": 16,
    "lora_layers": "all",
    "lr": 2e-4,
    "batch_size": 5,
    "grad_accum": 1,
    "grad_checkpoint": True,
    "augment": "flip_rot90",
    "warmup_steps": 20,
}

SAMPLES = 3
TEMPERATURE = 1.0
LETTERS = string.ascii_uppercase
SCALE = ", ".join(LETTERS[i] + "=" + str(10 * i) + "%" for i in range(11))
LETTER = re.compile(r"(?<![A-Za-z])([A-K])(?![A-Za-z])")


def question_lines():
    return "\n".join(q + ": " + ", ".join(api.QUESTIONS[q]) for q in api.QUESTIONS)


INSTRUCTIONS = (
    "This is an SDSS galaxy image. Galaxy Zoo volunteers answered ten questions about it. For each question, "
    "estimate the share of that question's volunteers who chose each answer, in tenths, written as one letter: "
    + SCALE + ". Reply with exactly ten lines, one per question in the order below. Each line holds one letter "
    "per answer, in the order listed, separated by single spaces. Write no question names, no explanation and "
    "no preamble: begin directly with the first line and stop after the tenth.\n"
    + question_lines()
)


def read_reply(text):
    """The 30 values from one reply. Line i belongs to question i. It is read only when it holds exactly k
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
            replies = api.ask_samples(self.predict, image, n=SAMPLES, temperature=TEMPERATURE)
        except Exception:
            replies = []
        lists = [api.normalise(read_reply(t or "")) for t in (replies or [])]
        if not lists:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.mean(lists)))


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
    """The program has one kind of request (sampled several times). The target is ten lines in the order of
    api.QUESTIONS, each holding one capital letter per answer in the order of api.QUESTIONS[question],
    separated by single spaces. The letter is the answer's share of the question's volunteers (clipped and
    divided by the question's sum) rounded to the nearest tenth: A=0%, B=10%, ..., K=100%. For a question nobody
    was asked for this galaxy (its fractions are None, or they sum to 0) every answer gets an equal share 1/k,
    rounded the same way. request_text is not used."""
    return "\n".join(" ".join(LETTERS[int(10 * s + 0.5)] for s in shares_of(q, fractions))
                     for q in api.QUESTIONS)
