"""One request per (question, answer), for all ten questions and all 30 answers, so no scored place is left unread.
A request is the image, then an instruction tagged "[question <name> answer <answer>]". It asks: "of nine volunteers
who were asked this question, how many answered <answer>?". The reply starts with that single digit. The instruction
then asks for ten more lines with the nine-counts of every question's answers. Only the probabilities of the first
written token are read (api.ask_probabilities, at most 2 new tokens), so the tail is never generated while scoring.
An answer's value is the expected d/9 over the ten digit tokens' probabilities, the probabilities taken relative to
their sum. Each question's values are divided by their sum (api.normalise) and clipped. A place whose digit tokens
all get probability 0, or whose call fails, stays without a value.

Why: in 1200 s the best program (0.2372) trains about 18,000 pairs. Each pair is a full image pass that supervises a
single token, so each answer is learned from only a few hundred galaxies. Here the target keeps the same first
digit, the only token read, and adds the galaxy's 30 nine-counts after it. Cross-entropy on the tail makes every
image pass train the image features on all ten questions. That costs about 40% more tokens per pair for about 30
times more labels. Scoring is unchanged: one-token prefills, as in the best program (536 s). The config is the best
one's (224 px, rank 16, lr 5e-4).

No optimisation step. No examples. The program carries no numbers of its own. The 9 is the scale named in the
question text, not a fitted value."""

import re

import dspy

from search import program_api as api

IDEA = "Best per-answer nine-count readout; each training target also carries all 30 nine-counts after the read digit, so every image pass supervises 31 labels instead of one."

CONFIG = {'image_size': 224, 'lora_rank': 16, 'lr': 0.0005, 'batch_size': 8, 'grad_accum': 2, 'augment': 'flip_rot90'}

INTRO = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered questions "
         "about its shape. ")

DIGITS = tuple(str(d) for d in range(10))
TAG = re.compile(r"\[question ([^\s\]]+) answer ([^\s\]]+)\]")


def key(question, answer):
    return question + "__" + answer


def instructions(question, answer):
    listed = ", ".join(f"'{a}'" for a in api.QUESTIONS[question])
    return (INTRO + f"[question {question} answer {answer}] This request is about the question '{question}', whose "
            f"answers are {listed}. Think of nine of the volunteers who were asked this question. How many of the "
            f"nine answered '{answer}'? Start the reply with that single digit from 0 to 9 on its own line. Then "
            "write ten lines, one per Galaxy Zoo question in its usual order, each holding the nine-counts of that "
            "question's answers in their usual order, separated by single spaces.")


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


def digit(s):
    return str(min(9, max(0, int(9.0 * s + 0.5))))


def target_reply(request_text, fractions):
    """Every request of this program is about one answer of one question, named by its tag
    "[question <name> answer <answer>]" in the request text. The target has two parts.
    * First line: the answer token, one digit round(9 * s) (halves rounded up, kept within 0..9), s being the
      volunteers' share of that answer. This is the only token the program reads.
    * Then ten lines in the order of api.QUESTIONS. Each holds that question's digits round(9 * s) for its answers in
      the order of api.QUESTIONS[question], separated by single spaces (e.g. "7 2 0").
    A question nobody was asked for this galaxy (its fractions are None) counts as equal shares 1/k, in the first
    line and in the tail. That gives "5" for two answers, "3" for three and "2" for four or six. A request without a
    known tag (this does not happen in this program) gets "0"."""
    m = TAG.search(str(request_text))
    if not m or m.group(1) not in api.QUESTIONS or m.group(2) not in api.QUESTIONS[m.group(1)]:
        return "0"
    q, a = m.group(1), m.group(2)
    first = digit(shares(q, fractions)[api.QUESTIONS[q].index(a)])
    tail = "\n".join(" ".join(digit(v) for v in shares(x, fractions)) for x in api.QUESTIONS)
    return first + "\n" + tail
