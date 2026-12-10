"""One request per (question, answer), for all ten questions and all 30 answers. No question is left unread, so the
scorer never has to fill a place with 1/k. Each request is the image, then an instruction tagged
"[question <name> answer <answer>]". It names the question and all its answers, then asks: "of nine volunteers who
were asked this question, how many answered <answer>?" The reply is a single digit. Only the probabilities of the
first written token are read (api.ask_probabilities, at most 2 new tokens).

The value of an answer is the expected value of d/9 over the ten digit tokens' probabilities, the probabilities
taken relative to their sum. A question's values are then divided by their sum (api.normalise) and clipped. An
answer whose digit tokens all get probability 0, or whose call fails, stays without a value.

Why: the best earlier candidate (0.2410) read questions with more than two answers through the probability of the
majority answer. That is the chance an answer wins, not its share. Shares on those questions (smooth-or-featured,
how-rounded, bulge-size, spiral-winding, spiral-arm-count ...) are spread out, so this readout is biased toward 0
and 1. Here every answer gets the same count scale that worked on the two-answer questions. The cross-entropy-trained
digit distribution's expectation estimates the share directly. The calls are one-token prefills at 224 px: 30 per
galaxy, about three times the earlier 3,000 calls, which took 178 s.

No optimisation step. No examples. The program carries no numbers of its own. The 9 is the scale named in the
question text, not a fitted value."""

import re

import dspy

from search import program_api as api

IDEA = "Per-answer 'how many of nine chose this answer' digit call for all 30 answers; expected digit/9, normalised per question; 224 px."

CONFIG = {'image_size': 224, 'lora_rank': 16, 'lr': 0.0005, 'batch_size': 8, 'grad_accum': 2, 'augment': 'flip_rot90'}

INTRO = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered questions "
         "about its shape. ")

DIGITS = tuple(str(d) for d in range(10))
TAG = re.compile(r"\[question ([a-z0-9-]+) answer ([a-z0-9-]+)\]")


def key(question, answer):
    return question + "__" + answer


def instructions(question, answer):
    listed = ", ".join(f"'{a}'" for a in api.QUESTIONS[question])
    return (INTRO + f"[question {question} answer {answer}] This request is about the question '{question}', whose "
            f"answers are {listed}. Think of nine of the volunteers who were asked this question. How many of the "
            f"nine answered '{answer}'? Reply with a single digit from 0 to 9 and nothing else.")


def expected_share(res):
    """Expected d/9 over the digit tokens' probabilities (relative to their sum); None when they are all 0."""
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
    return sum(p * d / 9.0 for d, p in enumerate(ps)) / total


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a)))
                    for q in api.QUESTIONS for a in api.QUESTIONS[q]}

    def forward(self, image):
        found = {}
        for q in api.QUESTIONS:
            vals = []
            for a in api.QUESTIONS[q]:
                try:
                    res = api.ask_probabilities(self.ask[key(q, a)], image, list(DIGITS), max_tokens=2)
                except Exception:
                    res = None
                vals.append(expected_share(res))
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


def target_reply(request_text, fractions):
    """Every request of this program is about one answer of one question, named by its tag
    "[question <name> answer <answer>]" in the request text. The target is one digit: round(9 * s) (halves rounded
    up, kept within 0..9), s being the volunteers' share of that answer. A question nobody was asked for this
    galaxy (its fractions are None) counts as equal shares 1/k. That gives "5" for two answers, "3" for three and
    "2" for four or six. A request without a known tag (this does not happen in this program) gets "0"."""
    m = TAG.search(str(request_text))
    if not m or m.group(1) not in api.QUESTIONS or m.group(2) not in api.QUESTIONS[m.group(1)]:
        return "0"
    q, a = m.group(1), m.group(2)
    s = shares(q, fractions)[api.QUESTIONS[q].index(a)]
    return str(min(9, max(0, int(9.0 * s + 0.5))))
