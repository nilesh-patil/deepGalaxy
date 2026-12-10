"""Cross-entropy training on noisy percentages makes the adapter's reply distribution an estimate of the
volunteers' shares. Greedy decoding then writes only its most likely digits, and that mode is one-sided and
biased toward round values. This file averages instead. It draws several replies at temperature 1 (the
harness sets and records the seeds) and takes their plain mean, which approximates the expected value that
RMSE rewards.

The reply is compact: ten lines "<question>: N N ...". It is about half the tokens of the answer-named format,
which keeps several samples per galaxy inside the scoring clock. Each sample is parsed and each question
divided by its sum. Then the samples are averaged place by place over the samples that have a value there, and
the result is clipped. The image is 256 px and the adapter has rank 32.

Repair after the short trial ran out of time: the untrained model, sampled at temperature 1, tends to write
long explanations up to the token limit on every sample. The instruction now asks firmly for the ten lines
only, with no reasoning or preamble, and the number of samples is three instead of four. The idea (plain mean
of temperature-1 samples of the compact reply) is unchanged.
"""

import re

import dspy

from search import program_api as api

IDEA = "Compact ten-line reply; read the plain mean of 3 temperature-1 samples (expected value of the trained distribution) instead of greedy mode."

CONFIG = {
    "image_size": 256,
    "lora_rank": 32,
    "lora_layers": "all",
    "lr": 2e-4,
    "augment": "flip_rot90",
}

SAMPLES = 3
TEMPERATURE = 1.0


def answer_order_lines():
    return "\n".join(q + ": " + " ".join(api.QUESTIONS[q]) for q in api.QUESTIONS)


INSTRUCTIONS = (
    "This is an SDSS galaxy image. Galaxy Zoo volunteers answered ten questions about it. For each question, "
    "estimate the percentage of volunteers who chose each answer. Reply with exactly ten lines, one per question "
    "in the order below. Each line is the question name, a colon, then the percentages of its answers in the "
    "order listed, as whole numbers separated by spaces and adding up to 100. Do not explain, do not think "
    "aloud, and write no preamble: begin your reply directly with the first line and stop after the tenth. "
    "Write nothing else.\n"
    + answer_order_lines()
)

LINE = re.compile(r"^[\s*#>-]*([A-Za-z][A-Za-z-]*[A-Za-z])\s*\**\s*:\s*(.*)$")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def read_reply(text):
    """The 30 values from a compact reply. Percentages become fractions; a question without a readable line
    stays without a value."""
    found = {}
    for line in (text or "").splitlines():
        m = LINE.match(line)
        if not m:
            continue
        q = m.group(1).strip().lower()
        if q not in api.QUESTIONS or q in found:
            continue
        rest = m.group(2)
        k = len(api.QUESTIONS[q])
        if "=" in rest:
            vals = api.parse_question(rest, q)
            if any(v is not None for v in vals):
                found[q] = list(vals)
            continue
        nums = NUMBER.findall(rest)
        if len(nums) == k:
            found[q] = [float(x) / 100.0 for x in nums]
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
    """The program has one kind of request (sampled several times), so the target is always the same ten
    lines in the order of api.QUESTIONS. Each line is "<question>: N N ...", where N is each answer's share of
    the question's volunteers as a whole percentage (rounded), in the order of api.QUESTIONS[question]. For a
    question nobody was asked for this galaxy (its fractions are None) the line gives every answer an equal
    share: 100/k rounded, k being the number of its answers. request_text is not used."""
    return "\n".join(q + ": " + " ".join(str(int(round(100 * s))) for s in shares_of(q, fractions))
                     for q in api.QUESTIONS)
