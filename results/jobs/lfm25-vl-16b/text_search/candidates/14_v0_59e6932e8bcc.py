"""One request per (question, answer), for all ten questions and all 30 answers, so no scored place is left unread.
A request is the image, then a short instruction tagged "[question <name> answer <answer>]": "of nine volunteers
who were asked this question, how many answered <answer>?". The reply is a single digit. Only the probabilities of
the first written token are read (api.ask_probabilities, at most 2 new tokens). An answer's value is the expected
d/9 over the ten digit tokens' probabilities, the probabilities taken relative to their sum. Each question's values
are divided by their sum (api.normalise) and clipped. A place whose digit tokens all get probability 0, or whose
call fails, stays without a value.

Why: resolution has not paid off so far. 224 px beat 424 px for the per-question program (0.2410 vs 0.2422), and
224 px per-answer (0.2372) beat 336 px hybrid (0.2429). The number of training steps has paid off. The image
processor raises small images to at least 64 image tokens by default, so 224 px is really served as about 256 px.
Here the image is 192 px and the processor's minimum is lowered to 36 tokens, so the image takes 36 tokens, and the
vision encoder sees 192 px instead of 256. The galaxy sits in the centre of the frame and keeps about 90 px across
(Kaggle Galaxy Zoo CNNs used 69 px crops). The prompt is about half the earlier length. Together these make each
training pair much shorter, so more pairs fit in the 1200 s. Batch 16 and lr 6e-4 suit the shorter sequences.

No optimisation step. No examples. The program carries no numbers of its own. The 9 is the scale named in the
question text, not a fitted value."""

import re

import dspy

from search import program_api as api

IDEA = "Per-answer nine-count digit calls (all 30), 192 px with the processor's image-token floor lowered to 36, short prompts, batch 16: more training steps for the same clock."

CONFIG = {'image_size': 192, 'processor_kwargs': {'min_image_tokens': 36}, 'lora_rank': 16, 'lr': 0.0006,
          'batch_size': 16, 'grad_accum': 1, 'warmup_steps': 30, 'augment': 'flip_rot90'}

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
