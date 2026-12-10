"""One call per (question, answer), each reply a single digit, read through the probabilities of the digit tokens.

Why: RMSE is minimised by the conditional mean of the vote share. A model trained with cross-entropy on a one-token
target learns a distribution over that token. The expected value over the ten digit tokens is the mean of its
belief, with no sampling noise and no greedy mode bias. The digit d stands for the percentage 100*d/9 (0 = nobody,
9 = everybody). Its rounding error, at most 1/18 and uniform, is small next to the model's own error.

Each request names one question and one answer and asks for one digit, so each training pair has a one-token
target. Every training token is about a single vote share.

Tree: the questions are walked from api.FIRST_QUESTION. The follow-ups of an answer are asked unless the model's
greedy reply for that answer is "0" (the most probable digit), i.e. unless the reply rules it out. A place whose
probabilities could not be read is followed too. A question reached only through an answer of about 0 share was
put to at most one or two volunteers, and 1/k is about as good as any value there. Questions the tree cannot reach
from the first question are always asked.

Read-out: per answer, the expected percentage over the digit-token probabilities, turned into a fraction; each
question divided by its sum; clipped. A place whose probabilities could not be read stays without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("One call per answer: reply one digit 0-9 = share in ninths; value = expected value over the digit-token "
        "probabilities (the mean, not the greedy mode); tree walked, follow-ups skipped only where the greedy digit is 0.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 512}}, 'lr': 0.0005, 'batch_size': 32, 'warmup_steps': 30}

DIGITS = "0123456789"


def percent_of(digit):
    """The percentage a written digit stands for, as the instruction states it: 100*d/9."""
    return 100.0 * int(digit) / 9.0


def key(question, answer):
    return question + "|" + answer


def instructions(question, answer):
    answers = ", ".join(api.QUESTIONS[question])
    return ("Question: " + question + "\nAnswer: " + answer + "\n"
            "Galaxy Zoo volunteers were asked '" + question + "' about this SDSS galaxy (answers: " + answers + "). "
            "Reply with one digit from 0 to 9: the share of volunteers who answered '" + answer + "', in ninths "
            "(digit d means 100*d/9 percent: 0 = nobody, 9 = everybody).")


def reachable():
    seen = {api.FIRST_QUESTION}
    for follow in api.FOLLOW_UP.values():
        seen.update(follow)
    return seen


def digit_probs(reply):
    """Probabilities of the ten digit tokens from what api.ask_probabilities returned (keys stripped; log
    probabilities turned into probabilities)."""
    found = {}

    def scan(obj, depth):
        if not isinstance(obj, dict):
            return
        for k, v in obj.items():
            name = str(k).strip()
            if name in DIGITS and len(name) == 1 and isinstance(v, (int, float)) and not isinstance(v, bool):
                p = math.exp(v) if v < 0 else float(v)
                found[name] = found.get(name, 0.0) + p
        if not found and depth < 2:
            for v in obj.values():
                scan(v, depth + 1)

    scan(reply, 0)
    return found


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a)))
                    for q in api.QUESTIONS for a in api.QUESTIONS[q]}
        self.roots = [q for q in api.QUESTIONS if q not in reachable()]

    def share(self, question, answer, image):
        """(fraction, greedy digit) of one answer; (None, None) where the probabilities could not be read."""
        try:
            reply = api.ask_probabilities(self.ask[key(question, answer)], image, list(DIGITS), max_tokens=2)
        except Exception:
            return api.NO_VALUE, None
        probs = digit_probs(reply)
        total = sum(probs.values())
        if total <= 0:
            return api.NO_VALUE, None
        percent = sum(p * percent_of(d) for d, p in probs.items()) / total
        top = max(probs, key=probs.get)
        return percent / 100.0, top

    def forward(self, image):
        found, asked = {}, set()
        todo = [api.FIRST_QUESTION] + self.roots
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = []
            for a in api.QUESTIONS[q]:
                v, top = self.share(q, a, image)
                vals.append(v)
                if v is None or top != "0":
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
            found[q] = vals
        return api.result(api.clip(api.normalise(api.values(found))))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = list(fractions)[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, float(v))) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def field_value(text, label):
    """The rest of the first line of `text` that starts with `label` (after stripping), stripped; None if none."""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(label):
            return s[len(label):].strip()
    return None


def target_reply(request_text, fractions):
    """Each request names one question and one answer (lines "Question: <q>" and "Answer: <a>" of the request).
    The target is one digit d = the volunteers' share of that answer times 9, rounded half up (0 = nobody,
    9 = everybody). A question nobody was asked for this galaxy (fractions None) gets equal shares, so the digit is
    round(9/k) for its k answers. A request whose question/answer cannot be read from its text (e.g. instructions
    rewritten without those lines) gets the ten-line reply "<question>: <answer>=N ..." with whole percentages, the
    same equal-shares rule included."""
    text = request_text or ""
    q_text = field_value(text, "Question:")
    a_text = field_value(text, "Answer:")
    if q_text and a_text:
        q = q_text.split()[0] if q_text.split() else ""
        a = a_text
        if q in api.QUESTIONS and a in api.QUESTIONS[q]:
            s = shares(q, fractions)[list(api.QUESTIONS[q]).index(a)]
            return str(int(math.floor(9.0 * s + 0.5)))
    lines = []
    for q in api.QUESTIONS:
        parts = [a + "=" + str(int(round(100 * s))) for a, s in zip(api.QUESTIONS[q], shares(q, fractions))]
        lines.append(q + ": " + " ".join(parts))
    return "\n".join(lines)
