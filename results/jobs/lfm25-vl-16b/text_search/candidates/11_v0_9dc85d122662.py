"""One request per galaxy: the image, then an instruction asking for ten compact lines, one per question in the
order of api.QUESTIONS, bare percentages in the order of that question's answers, no names. The model answers it six
times: once greedily and five times sampled at temperature 1.0, with seeds set by the harness. Each reply is read by
a dedicated parser. A line is read by question name when it starts with "<question>:", otherwise by position, and
only if it holds exactly one number per answer. Percentages are turned into fractions, and each question's values
are divided by their sum. The six lists are averaged with a plain mean, place by place, over the replies that gave a
value. The mean is divided by its sum per question again and clipped. A question that no reply read stays without a
value.

Why: the compact text call scored 0.2632 from one greedy reply, which is the model's single most likely number. RMSE
rewards the expected share. After cross-entropy training on the written percentages, sampling at temperature 1.0
draws from the trained reply distribution, so the mean of replies estimates the expectation. The earlier sampling
candidate failed only on time, because its replies carried question and answer names (about 250 tokens). Compact
replies are about 50 tokens, and one greedy pass over the 300 took 66 s, so six replies per galaxy fit well inside
1200 s.

No optimisation step. No examples. The program carries no numbers of its own."""

import re

import dspy

from search import program_api as api

IDEA = "Compact ten-line call (bare percentages), greedy + 5 sampled replies at T=1.0, plain mean: expected share instead of the mode, short enough to score."

N_SAMPLES = 5
TEMPERATURE = 1.0

CONFIG = {'lora_rank': 32, 'lr': 0.0003, 'batch_size': 8, 'warmup_steps': 30, 'augment': 'flip_rot90'}

INSTRUCTIONS = (
    "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered ten questions "
    "about its shape. For each question, estimate what percentage of the volunteers who were asked it chose each "
    "answer. Reply with exactly ten lines and nothing else, one line per question, in the order listed below. A line "
    "holds only the percentages of that question's answers, in the order its answers are listed, as whole numbers "
    "from 0 to 100 separated by single spaces and adding up to 100. Do not write question names or answer names. "
    "The questions, each with its answers in order:\n"
    + "\n".join(q + ": " + ", ".join(api.QUESTIONS[q]) for q in api.QUESTIONS))

NUMBER = re.compile(r"\d+(?:\.\d+)?")


def read_compact(text):
    """Ten compact lines -> 30 values (percentages turned into fractions). A line may start with a known question
    name and a colon; otherwise the i-th non-empty line is the i-th question. A question whose line is missing or
    does not hold exactly one number per answer stays without a value."""
    order = list(api.QUESTIONS)
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    found = {}
    for i, raw in enumerate(lines):
        body, q = raw, None
        if ":" in raw:
            head, body = raw.rsplit(":", 1)
            words = head.strip().lower().split()
            if words and words[-1] in api.QUESTIONS:
                q = words[-1]
        if q is None and i < len(order):
            q = order[i]
        if q is None or q in found:
            continue
        nums = NUMBER.findall(body)
        if len(nums) == len(api.QUESTIONS[q]):
            found[q] = [float(n) / 100.0 for n in nums]
    return api.values(found)


def read(text):
    return api.normalise(read_compact(text))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        replies = [api.ask(self.predict, image)]
        try:
            replies += list(api.ask_samples(self.predict, image, n=N_SAMPLES, temperature=TEMPERATURE))
        except Exception:
            pass
        vals = api.mean([read(r) for r in replies])
        return api.result(api.clip(api.normalise(vals)))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    vals = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in vals):
        return [1.0 / k] * k
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    return [v / total for v in vals] if total > 0 else [1.0 / k] * k


def compact_line(question, fractions):
    return " ".join(str(int(round(100 * v))) for v in shares(question, fractions))


def target_reply(request_text, fractions):
    """Every request of this program, greedy or sampled, is the same compact ten-line request, so the target is
    always ten lines in the order of api.QUESTIONS. Each line is that question's percentages in the order of
    api.QUESTIONS[question], each rounded to a whole number and separated by single spaces, with no names
    (e.g. "80 15 5"). A question nobody was asked for this galaxy (its fractions are None) gets equal shares: 100
    split evenly and rounded, e.g. "33 33 33", "50 50", "25 25 25 25" or "17 17 17 17 17 17"."""
    return "\n".join(compact_line(q, fractions) for q in api.QUESTIONS)
