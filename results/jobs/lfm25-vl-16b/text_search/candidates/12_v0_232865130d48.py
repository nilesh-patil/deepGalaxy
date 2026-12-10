"""All ten questions are asked for every galaxy, so no scored question is left unread. Each request is the image,
then an instruction about one question, and every reply is a single digit. Only the probabilities of the first
written token are read (api.ask_probabilities, at most 2 new tokens).

* A question with two answers (a, b) gets one request tagged "[question <name>]": "of nine volunteers who were
  asked, how many answered a?". Digit d stands for the split a = d/9, b = (9-d)/9. The values are the expected value
  of that split over the ten digits' probabilities, taken relative to their sum.
* A question with k > 2 answers gets one request per answer, tagged "[question <name> answer <answer>]": "of nine
  volunteers who were asked, how many answered <answer>?". Each answer's value is the expected d/9 over the digit
  probabilities. The question's values are then divided by their sum.

Values are clipped. A place whose digit tokens all get probability 0 (or whose call fails) stays without a value.

Why: the best earlier program (0.2410) read multi-answer questions through the majority answer's probability.
That estimates the chance an answer wins, not its share. Here those questions get the same count readout as the
two-answer questions. Two-answer questions keep their single call, so a galaxy needs 4 + 22 = 26 one-token
prefills. Images are 336 px, more detail than 224 px and still short sequences. The language LoRA is rank 32.
Vision LoRA hurt earlier, so it stays off.

No optimisation step. No examples. The program carries no numbers of its own. The 9 is the scale named in the
question text, not a fitted value."""

import re

import dspy

from search import program_api as api

IDEA = "Hybrid count readout at 336 px, rank 32: nine-count split call per two-answer question, per-answer nine-count calls for multi-answer questions (normalised)."

CONFIG = {'image_size': 336, 'lora_rank': 32, 'lr': 0.0004, 'batch_size': 8, 'grad_accum': 2, 'warmup_steps': 30,
          'augment': 'flip_rot90'}

INTRO = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered questions "
         "about its shape. ")

DIGITS = tuple(str(d) for d in range(10))
ANSWER_TAG = re.compile(r"\[question ([a-z0-9-]+) answer ([a-z0-9-]+)\]")
QUESTION_TAG = re.compile(r"\[question ([a-z0-9-]+)\]")


def is_split(question):
    return len(api.QUESTIONS[question]) == 2


def key(question, answer=None):
    return question if answer is None else question + "__" + answer


def split_instructions(question):
    a, b = api.QUESTIONS[question]
    return (INTRO + f"[question {question}] This request is about the question '{question}', whose answers are "
            f"'{a}' and '{b}'. Think of nine of the volunteers who were asked this question. How many of the nine "
            f"answered '{a}' (the others answered '{b}')? Reply with a single digit from 0 to 9 and nothing else.")


def answer_instructions(question, answer):
    listed = ", ".join(f"'{a}'" for a in api.QUESTIONS[question])
    return (INTRO + f"[question {question} answer {answer}] This request is about the question '{question}', whose "
            f"answers are {listed}. Think of nine of the volunteers who were asked this question. How many of the "
            f"nine answered '{answer}'? Reply with a single digit from 0 to 9 and nothing else.")


def digit_probs(res):
    """The ten digit tokens' probabilities (0 where a digit is not listed); None when they are all 0."""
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
    return ps if sum(ps) > 0 else None


def expected(ps):
    """Expected d/9 over the digit probabilities, taken relative to their sum."""
    return sum(p * d / 9.0 for d, p in enumerate(ps)) / sum(ps)


def call(predictor, image):
    try:
        return digit_probs(api.ask_probabilities(predictor, image, list(DIGITS), max_tokens=2))
    except Exception:
        return None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        asks = {}
        for q in api.QUESTIONS:
            if is_split(q):
                asks[key(q)] = dspy.Predict(api.GalaxyVotes.with_instructions(split_instructions(q)))
            else:
                for a in api.QUESTIONS[q]:
                    asks[key(q, a)] = dspy.Predict(api.GalaxyVotes.with_instructions(answer_instructions(q, a)))
        self.ask = asks

    def forward(self, image):
        found = {}
        for q in api.QUESTIONS:
            if is_split(q):
                ps = call(self.ask[key(q)], image)
                if ps is None:
                    found[q] = [None, None]
                else:
                    total = sum(ps)
                    found[q] = [sum(p * d / 9.0 for d, p in enumerate(ps)) / total,
                                sum(p * (9 - d) / 9.0 for d, p in enumerate(ps)) / total]
            else:
                vals = []
                for a in api.QUESTIONS[q]:
                    ps = call(self.ask[key(q, a)], image)
                    vals.append(None if ps is None else expected(ps))
                found[q] = vals
        return api.result(api.clip(api.normalise(api.values(found))))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    vals = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in vals):
        return [1.0 / k] * k
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    return [v / total for v in vals] if total > 0 else [1.0 / k] * k


def digit(s):
    return str(min(9, max(0, int(9.0 * s + 0.5))))


def target_reply(request_text, fractions):
    """Every request of this program asks for one digit, round(9 * s) with halves rounded up and kept within 0..9.
    * Tagged "[question <name> answer <answer>]" (questions with more than two answers): s is the volunteers' share
      of that answer.
    * Tagged "[question <name>]" (two-answer questions): s is the volunteers' share of the question's first answer.
    A question nobody was asked for this galaxy (its fractions are None) counts as equal shares 1/k. That gives "5"
    for a two-answer question, "3" for an answer of a three-answer question and "2" for an answer of a four- or
    six-answer question. A request without a known tag (this does not happen in this program) gets "0"."""
    text = str(request_text)
    m = ANSWER_TAG.search(text)
    if m and m.group(1) in api.QUESTIONS and m.group(2) in api.QUESTIONS[m.group(1)]:
        q, a = m.group(1), m.group(2)
        return digit(shares(q, fractions)[api.QUESTIONS[q].index(a)])
    m = QUESTION_TAG.search(text)
    if m and m.group(1) in api.QUESTIONS:
        return digit(shares(m.group(1), fractions)[0])
    return "0"
