"""One request per galaxy, six sampled replies (temperature 1.0, the harness's seeds) averaged. The reply is
ten compact lines "<question>: N N ..." (whole percentages in the order of the question's answers); a parser of
its own reads them, each reply's questions are divided by their sums, the replies are averaged place by place,
divided by their sums again and clipped. The short reply keeps six samples cheap; averaging samples of the
trained model approximates its expected fractions rather than the greedy mode. The predictor caps its replies
at 160 new tokens (ten compact lines need well under 100), so an untrained model that rambles at T=1 cannot
spend the full 512 tokens on each of the six samples."""

import re

import dspy

from search import program_api as api

IDEA = "Single call, compact ten-line percentages, plain mean of six sampled replies at T=1 (expected value instead of greedy mode); 384 px, lr 4e-4, rotation augment."

CONFIG = {'image_size': 384, 'lr': 0.0004, 'batch_size': 2, 'grad_accum': 4, 'augment': 'flip_rot'}

N_SAMPLES = 6
REPLY_TOKENS = 160
LINE_RE = re.compile(r"^\s*([a-z][a-z-]*)\s*:\s*(.*)$")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def instruction_text():
    order = "\n".join(q + ": " + " ".join(a) for q, a in api.QUESTIONS.items())
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to "
            "ten questions about its shape; a follow-up question was asked only of volunteers whose earlier answer "
            "led to it. For each question, estimate what percentage of the volunteers who were asked it chose each "
            "answer. Reply with exactly ten lines and nothing else (no explanation), one per question in this "
            "order, each the question name, a colon and the whole-number percentages of its answers in the order "
            "listed here, separated by spaces and adding up to 100:\n" + order)


def parse_compact(text):
    """Ten compact lines -> 30 values (percentages as fractions); None for a question whose line is missing or
    does not hold exactly one number per answer."""
    found = {}
    for line in (text or "").splitlines():
        m = LINE_RE.match(line.strip().lower())
        if m is None:
            continue
        q = m.group(1)
        if q not in api.QUESTIONS or q in found:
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
    """Whatever the request, ten lines "<question>: N N ..." in the order of api.QUESTIONS, each N the whole
    percentage (rounded) of the volunteers who chose that answer, in the order of the question's answers. For a
    question nobody was asked for this galaxy (fractions None) the line is still written, with equal shares
    (round(100 / k) for each of its k answers). The request text is not used."""
    return "\n".join(q + ": " + " ".join(str(int(round(100 * s))) for s in question_shares(q, fractions))
                     for q in api.QUESTIONS)
