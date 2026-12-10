"""Per galaxy: one compact ten-line request, then one short request per two-answer question.

The compact request is the image, then an instruction asking for ten lines of bare percentages in the order of
api.QUESTIONS, no names. Its parser reads a line by question name when it starts with "<question>:", otherwise by
position. A line is read only with exactly one number per answer. The percentages are turned into fractions and each
question's values are divided by their sum. This gives values for every question.

Each two-answer question (yes/no and the like) also gets a request tagged "[question <name>]". It asks how many of
nine volunteers asked chose the first answer, and the reply is one digit. Only the probabilities of the first
written token are read. Digit d stands for the split d/9 and (9-d)/9. The question's values are the expected value
of that split over the ten digits' probabilities, taken relative to their sum. Where this call gives a value, it
replaces the written numbers of that question. Where it gives none, the written numbers stay. All values are
clipped.

Why: greedy written percentages are modes, and RMSE rewards expectations. For two-answer questions the expectation
comes from a single prefill. Questions with three or more answers keep their written numbers, so every question has
a value from one compact call. The calls are cheap: one reply of about 40 to 70 tokens and about four 1-token
replies. Training mixes the ten-line target with the one-digit targets, which share the image features.

No optimisation step. No examples. The program carries no numbers of its own. The 9 is the scale named in the
question text."""

import re

import dspy

from search import program_api as api

IDEA = "Compact ten-line text call for all values, plus a 1-token 'how many of nine' probability call per two-answer question whose expected value replaces that question's written numbers."

CONFIG = {'lora_rank': 32, 'lr': 0.0004, 'batch_size': 8, 'augment': 'flip_rot90'}

INTRO = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered questions "
         "about its shape. ")

TEN_LINES = (
    INTRO + "For each of the ten questions, estimate what percentage of the volunteers who were asked it chose each "
    "answer. Reply with exactly ten lines and nothing else, one line per question, in the order listed below. A line "
    "holds only the percentages of that question's answers, in the order its answers are listed, as whole numbers "
    "from 0 to 100 separated by single spaces and adding up to 100. Do not write question names or answer names. "
    "The questions, each with its answers in order:\n"
    + "\n".join(q + ": " + ", ".join(api.QUESTIONS[q]) for q in api.QUESTIONS))

DIGITS = tuple(str(d) for d in range(10))
TAG = re.compile(r"\[question ([a-z0-9-]+)\]")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
SPLIT_QUESTIONS = tuple(q for q in api.QUESTIONS if len(api.QUESTIONS[q]) == 2)


def split_instructions(question):
    a, b = api.QUESTIONS[question]
    return (INTRO + f"[question {question}] This request is about the question '{question}', whose answers are "
            f"'{a}' and '{b}'. Think of nine of the volunteers who were asked this question. How many of the nine "
            f"answered '{a}' (the others answered '{b}')? Reply with a single digit from 0 to 9 and nothing else.")


def read_compact(text):
    """Ten compact lines -> 30 values (percentages turned into fractions); None for a question whose line is
    missing or does not hold exactly one number per answer."""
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


def read_split(res):
    """Expected split over the digit tokens' probabilities (taken relative to their sum); None when they are all 0."""
    if isinstance(res, dict) and isinstance(res.get("probabilities"), dict):
        res = res["probabilities"]
    if not isinstance(res, dict):
        return None
    ps = []
    for o in DIGITS:
        p = res.get(o)
        try:
            p = float(p) if p is not None else 0.0
        except (TypeError, ValueError):
            p = 0.0
        ps.append(max(0.0, p))
    total = sum(ps)
    if total <= 0:
        return None
    first = sum(p * d / 9.0 for d, p in enumerate(ps)) / total
    second = sum(p * (9 - d) / 9.0 for d, p in enumerate(ps)) / total
    return [first, second]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(TEN_LINES))
        self.split = {q: dspy.Predict(api.GalaxyVotes.with_instructions(split_instructions(q)))
                      for q in SPLIT_QUESTIONS}

    def forward(self, image):
        vals = list(api.normalise(read_compact(api.ask(self.predict, image))))
        for q in SPLIT_QUESTIONS:
            try:
                res = api.ask_probabilities(self.split[q], image, list(DIGITS), max_tokens=2)
            except Exception:
                res = None
            pair = read_split(res)
            if pair is not None:
                vals[api.question_slice(q)] = pair
        return api.result(api.clip(vals))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    vals = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in vals):
        return [1.0 / k] * k
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    return [v / total for v in vals] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """Two kinds of request, told apart by the tag "[question <name>]" in the request text.
    * Tagged request about a two-answer question: the target is the single digit round(9 * s) (halves rounded up,
      kept within 0..9), s being the volunteers' share of the question's first answer. A question nobody was asked
      for this galaxy (fractions None) counts as equal shares, so the digit is "5".
    * Untagged request (the compact ten-line request): ten lines in the order of api.QUESTIONS, each that
      question's percentages in the order of its answers, rounded to whole numbers and separated by single spaces,
      no names (e.g. "80 15 5"). A question nobody was asked gets equal shares: 100 split evenly and rounded, e.g.
      "33 33 33" or "50 50"."""
    m = TAG.search(str(request_text))
    if m and m.group(1) in api.QUESTIONS and len(api.QUESTIONS[m.group(1)]) == 2:
        s = shares(m.group(1), fractions)[0]
        return str(min(9, max(0, int(9.0 * s + 0.5))))
    return "\n".join(" ".join(str(int(round(100 * v))) for v in shares(q, fractions)) for q in api.QUESTIONS)
