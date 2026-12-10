"""One request per (question, answer), walking the Galaxy Zoo decision tree from api.FIRST_QUESTION. For a question
that is reached, every one of its answers gets one request. A request is the image, then a short instruction
tagged "[question <name> answer <answer>]": "of nine volunteers who were asked this question, how many answered
<answer>?". The reply is a single digit. Only the probabilities of the first written token are read
(api.ask_probabilities, at most 2 new tokens). An answer's value is the expected d/9 over the ten digit tokens'
probabilities, the probabilities taken relative to their sum.

The follow-ups of an answer are asked unless that answer is ruled out: its expected count is exactly 0, meaning all
of its probability sits on the digit "0". An answer that gave no value is not ruled out. A question reached from
several answers is asked if any of them is not ruled out. Each question's values are divided by their sum
(api.normalise) and clipped. A place whose digit tokens all get probability 0, or whose call fails, stays without a
value. So does a question that is never reached.

Why: the best program so far (0.2372) asks all 30 answers for every training galaxy. For a question nobody was
asked, the target is the equal-share digit, which is never scored. Here the training stand-in writes the digit "0"
for an answer with a share below 1/18. Its follow-ups are then not asked, so no training pair is spent on them.
While scoring, the trained model almost never puts all its probability on "0", so nearly every question is still
asked and read. The prompt is also cut to about half its earlier length, so more pairs fit in the 1200 s. The
config is the best one's: 224 px, rank 16, lr 5e-4.

No optimisation step. No examples. The program carries no numbers of its own. The 9 is the scale named in the
question text, not a fitted value."""

import re

import dspy

from search import program_api as api

IDEA = "Per-answer nine-count digit calls walking the tree (follow-ups skipped only when the parent answer's count is exactly 0), short prompts, 224 px: training pairs go to reached questions."

CONFIG = {'image_size': 224, 'lora_rank': 16, 'lr': 0.0005, 'batch_size': 8, 'grad_accum': 2, 'augment': 'flip_rot90'}

DIGITS = tuple(str(d) for d in range(10))
TAG = re.compile(r"\[question ([^\s\]]+) answer ([^\s\]]+)\]")


def key(question, answer):
    return question + "__" + answer


def instructions(question, answer):
    listed = ", ".join(api.QUESTIONS[question])
    return (f"[question {question} answer {answer}] Galaxy Zoo question '{question}' (answers: {listed}). Of nine "
            f"volunteers asked this, how many answered '{answer}'? Reply with one digit, 0 to 9.")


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

    def call(self, question, answer, image):
        try:
            res = api.ask_probabilities(self.ask[key(question, answer)], image, list(DIGITS), max_tokens=2)
        except Exception:
            res = None
        return expected_share(res)

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked or q not in api.QUESTIONS:
                continue
            asked.add(q)
            vals = [self.call(q, a, image) for a in api.QUESTIONS[q]]
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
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
    "2" for four or six. Such questions are rarely requested, because their parent answer's digit is then "0" and
    the walk stops there. A request without a known tag (this does not happen in this program) gets "0"."""
    m = TAG.search(str(request_text))
    if not m or m.group(1) not in api.QUESTIONS or m.group(2) not in api.QUESTIONS[m.group(1)]:
        return "0"
    q, a = m.group(1), m.group(2)
    s = shares(q, fractions)[api.QUESTIONS[q].index(a)]
    return str(min(9, max(0, int(9.0 * s + 0.5))))
