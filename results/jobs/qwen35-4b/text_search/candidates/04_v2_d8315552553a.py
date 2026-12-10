"""One request per galaxy, four sampled replies (temperature 1.0, the harness's seeds) averaged. The reply is
ten numbered compact lines "<n>: N N ..." (n the question's place 1..10 in the order of api.QUESTIONS, then the
whole percentages in the order of the question's answers); a parser of its own reads them (a line may also start
with the question's name instead of its number), each reply's questions are divided by their sums, the replies
are averaged place by place, divided by their sums again and clipped. Numbering the lines instead of writing the
question names keeps each reply near 120 tokens, so the predictor caps its replies at 128 new tokens; with four
samples instead of six that more than halves the tokens an untrained model that rambles at T=1 can spend per
galaxy (the earlier version, six samples of up to 160 tokens, did not finish its short trial in time). Averaging
samples of the trained model approximates its expected fractions rather than the greedy mode."""

import re

import dspy

from search import program_api as api

IDEA = "Single call, numbered compact ten-line percentages, plain mean of four sampled replies at T=1 (expected value instead of greedy mode); 384 px, lr 4e-4, rotation augment."

CONFIG = {'image_size': 384, 'lr': 0.0004, 'batch_size': 2, 'grad_accum': 4, 'augment': 'flip_rot'}

N_SAMPLES = 4
REPLY_TOKENS = 128
ORDER = list(api.QUESTIONS)
LINE_RE = re.compile(r"^\s*([a-z0-9][a-z0-9-]*)\s*[:.)]\s*(.*)$")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def instruction_text():
    order = "\n".join(str(i + 1) + " " + q + ": " + " ".join(api.QUESTIONS[q]) for i, q in enumerate(ORDER))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to "
            "ten questions about its shape; a follow-up question was asked only of volunteers whose earlier answer "
            "led to it. For each question, estimate what percentage of the volunteers who were asked it chose each "
            "answer. Reply with exactly ten lines and nothing else (no explanation), one per question in this "
            "order, each the question's number, a colon and the whole-number percentages of its answers in the "
            "order listed here, separated by spaces and adding up to 100 (for example '1: 60 35 5'):\n" + order)


def parse_compact(text):
    """Ten numbered compact lines -> 30 values (percentages as fractions); a line may start with the question's
    number (1..10) or its name. None for a question whose line is missing or does not hold exactly one number
    per answer."""
    found = {}
    for line in (text or "").splitlines():
        m = LINE_RE.match(line.strip().lower())
        if m is None:
            continue
        key = m.group(1)
        if key.isdigit():
            idx = int(key) - 1
            if idx < 0 or idx >= len(ORDER):
                continue
            q = ORDER[idx]
        elif key in api.QUESTIONS:
            q = key
        else:
            continue
        if q in found:
            continue
        nums = NUM_RE.findall(m.group(2))
        if len(nums) == len(api.QUESTIONS[q]):
            found[q] = [float(x) / 100.0 for x in nums]
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = dspy.Predict(api.GalaxyVotes.with_instructions(instruction_text()), max_tokens=REPLY_TOKENS)

    def forward(self, image):
        replies = api.ask_samples(self.ask, image, N_SAMPLES, temperature=1.0)
        lists = [api.normalise(parse_compact(r)) for r in replies]
        return api.result(api.clip(api.normalise(api.mean(lists))))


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


def target_reply(request_text, fractions):
    """Whatever the request, ten lines "<n>: N N ..." in the order of api.QUESTIONS, n the question's place
    (1..10), each N the whole percentage (rounded) of the volunteers who chose that answer, in the order of the
    question's answers. For a question nobody was asked for this galaxy (fractions None) the line is still
    written, with equal shares (round(100 / k) for each of its k answers). The request text is not used."""
    return "\n".join(str(i + 1) + ": " + " ".join(str(int(round(100 * s))) for s in question_shares(q, fractions))
                     for i, q in enumerate(ORDER))
