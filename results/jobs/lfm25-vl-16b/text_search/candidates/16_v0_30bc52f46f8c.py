"""One request per (question, answer), for all ten questions and all 30 answers. A request is the image, then an
instruction tagged "[question <name> answer <answer>]". The instruction states the question in plain words, as
Galaxy Zoo put it to volunteers (for example "Is there a sign of a bar feature through the centre of the
galaxy?"). It also says who was asked: the parent answers that lead to it, read from api.FOLLOW_UP. It lists the
answers, then asks: "of nine volunteers who were asked this question, how many answered <answer>?". The reply is a
single digit. Only the probabilities of the first written token are read (api.ask_probabilities, at most 2 new
tokens).

An answer's value is the expected d/9 over the ten digit tokens' probabilities, the probabilities taken relative to
their sum. Each question's values are divided by their sum (api.normalise) and clipped. A place whose digit tokens
all get probability 0, or whose call fails, stays without a value.

Why: twenty minutes is little time to learn what a hyphenated label like 'bulge-size' or 'edge-on-bulge' means
from targets alone. A sentence about what to look at ("how prominent is the central bulge compared with the rest
of the galaxy") lets the model's existing visual and language knowledge point at the right feature from the first
steps. The note on who was asked tells it that, for example, bar shares are among volunteers who already saw a
face-on disk. The readout and config are those of the best program so far (0.2372), so this tests the wording
alone. A question name without a description here falls back to its name.

No optimisation step. No examples. The program carries no numbers of its own. The 9 is the scale named in the
question text, not a fitted value."""

import re

import dspy

from search import program_api as api

IDEA = "Per-answer nine-count digit calls (all 30) with plain-language Galaxy Zoo question wording and who-was-asked context from the tree; best config (224 px, rank 16)."

CONFIG = {'image_size': 224, 'lora_rank': 16, 'lr': 0.0005, 'batch_size': 8, 'grad_accum': 2, 'augment': 'flip_rot90'}

DIGITS = tuple(str(d) for d in range(10))
TAG = re.compile(r"\[question ([^\s\]]+) answer ([^\s\]]+)\]")

WORDING = {
    'smooth-or-featured': "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features or "
                          "a disk, or is it a star or image artifact rather than a galaxy?",
    'disk-edge-on': "Could this be a disk viewed edge-on?",
    'has-spiral-arms': "Is there any sign of a spiral arm pattern?",
    'bar': "Is there a sign of a bar feature through the centre of the galaxy?",
    'bulge-size': "How prominent is the central bulge, compared with the rest of the galaxy?",
    'how-rounded': "How rounded is the smooth galaxy: completely round, in between, or cigar-shaped?",
    'edge-on-bulge': "Does the edge-on galaxy have a bulge at its centre, and if so, what shape is it?",
    'spiral-winding': "How tightly wound do the spiral arms appear?",
    'spiral-arm-count': "How many spiral arms are there?",
    'odd': "Is there anything odd about the image, such as a ring, lens, dust lane, disturbance or merger?",
    'anything-odd': "Is there anything odd about the image, such as a ring, lens, dust lane, disturbance or merger?",
}


def key(question, answer):
    return question + "__" + answer


def asked_after(question):
    """The parent answers that lead to a question, from the tree; empty for the first question."""
    return [(pq, pa) for (pq, pa), follow in api.FOLLOW_UP.items() if question in follow]


def instructions(question, answer):
    listed = ", ".join(f"'{a}'" for a in api.QUESTIONS[question])
    parents = asked_after(question)
    if parents:
        who = ("It was asked of volunteers who had answered "
               + " or ".join(f"'{pa}' to '{pq}'" for pq, pa in parents) + ". ")
    else:
        who = "Every volunteer was asked this first. "
    return (f"[question {question} answer {answer}] This is an image of a galaxy from the Sloan Digital Sky Survey. "
            f"Galaxy Zoo question '{question}': {WORDING.get(question, question)} {who}Answers: {listed}. Of nine "
            f"volunteers asked this question, how many answered '{answer}'? Reply with one digit, 0 to 9.")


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
