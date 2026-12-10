"""One call per (question, answer), walking the tree as in d02475881828. The value is the expected value over the
probabilities of the first written token, a digit: the share in ninths. The difference from d02475881828 is in
what each training pair teaches.

Why: training is compute-bound. Each pair costs one pass of the image through the vision encoder and the LM.
d02475881828 used 1874 steps of 32 pairs, and each pair carried a single target digit, so the model saw about
60k digit labels in 20 minutes. Here the requested reply is that digit followed by the galaxy's whole label: ten
lines "A 810", "B 27", ... (A-J = the questions in Galaxy Zoo order, one dithered ninths digit per answer, "-"
for a question nobody was asked). Teacher-forced cross-entropy then trains about 30 digits plus the "asked or not"
structure from the same image pass, for a few dozen extra target tokens. The extra lines are part of the reply
the instruction asks for; the program reads only the first token (max_tokens=1), whose meaning the instruction
states (digit d = 100*d/9 percent).

Dithered digits: floor(9*share + u), u in [0, 1) a fixed hash of (question, answer, fractions). Over galaxies the
expected digit is exactly 9*share, so the expected value over the digit probabilities estimates the share. The
first digit and the same answer's digit in the block use the same u, so they always agree.

Tree: walked from api.FIRST_QUESTION. The follow-ups of an answer are asked unless the model's most probable digit
for it is 0. A place whose probabilities could not be read is followed too. Questions the tree cannot reach are
always asked.

Read-out: per answer, the expected percentage over the digit-token probabilities, turned into a fraction; each
question divided by its sum; clipped. A place whose probabilities could not be read stays without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("Per-answer ninths digit read as expected value over digit-token probabilities (as d02475881828), but each "
        "training target also carries the galaxy's full ten-line digit block: ~30 digit labels per image pass.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 512}}, 'lora_rank': 64, 'lr': 0.0006, 'batch_size': 32,
          'warmup_steps': 40, 'augment': 'flip_rot'}

DIGITS = "0123456789"
ORDER = list(api.QUESTIONS)
LABELS = "ABCDEFGHIJ"


def percent_of(digit):
    """The percentage a written digit stands for, as the instruction states it: 100*d/9."""
    return 100.0 * int(digit) / 9.0


def key(question, answer):
    return question + "|" + answer


def instructions(question, answer):
    return ("Question: " + question + "\nAnswer: " + answer + "\n"
            "Galaxy Zoo volunteers were asked '" + question + "' about this SDSS galaxy. Reply with one digit: the "
            "share who answered '" + answer + "', in ninths (0 = nobody, 9 = everybody). Then write ten lines A-J, "
            "one per question in Galaxy Zoo order: the letter, a space, and one ninths digit per answer, or '-' if "
            "the question was not asked.")


def reachable():
    seen = {api.FIRST_QUESTION}
    for follow in api.FOLLOW_UP.values():
        seen.update(follow)
    return seen


def token_probs(reply, options):
    """Probabilities of the option tokens in what api.ask_probabilities returned (keys stripped; log probabilities
    turned into probabilities; a token listed twice summed)."""
    pairs = []

    def numeric(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def scan(obj, depth):
        if isinstance(obj, dict):
            if "token" in obj:
                name = str(obj.get("token")).strip()
                for field in ("logprob", "prob", "probability"):
                    if name in options and numeric(obj.get(field)):
                        pairs.append((name, float(obj.get(field))))
                        return True
            here = [(str(k).strip(), float(v)) for k, v in obj.items() if str(k).strip() in options and numeric(v)]
            if here:
                pairs.extend(here)
                return True
            if depth < 3:
                for v in obj.values():
                    if scan(v, depth + 1):
                        return True
        elif isinstance(obj, (list, tuple)) and depth < 3:
            found = False
            for v in obj:
                found = scan(v, depth + 1) or found
            return found
        return False

    scan(reply, 0)
    if not pairs:
        return {}
    as_log = all(v <= 0 for _, v in pairs)
    out = {}
    for name, v in pairs:
        out[name] = out.get(name, 0.0) + (math.exp(v) if as_log else v)
    return out


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a)))
                    for q in api.QUESTIONS for a in api.QUESTIONS[q]}
        self.roots = [q for q in api.QUESTIONS if q not in reachable()]

    def share(self, question, answer, image):
        """(fraction, most probable digit) of one answer; (None, None) where the probabilities could not be read."""
        try:
            reply = api.ask_probabilities(self.ask[key(question, answer)], image, list(DIGITS), max_tokens=1)
        except Exception:
            return api.NO_VALUE, None
        probs = token_probs(reply, list(DIGITS))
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


def asked(question, fractions):
    return all(v is not None for v in list(fractions)[api.question_slice(question)])


def dither(tag, fractions):
    """A fixed number in [0, 1) computed from `tag` and the fractions (FNV-1a hash plus a final mix); the same
    arguments always give the same number."""
    text = tag + "|" + ",".join("-" if v is None else format(float(v), ".6f") for v in list(fractions))
    h = 2166136261
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 16777619) % 4294967296
    h ^= h >> 16
    h = (h * 73244475) % 4294967296
    h ^= h >> 16
    return (h + 0.5) / 4294967296.0


def digit(question, answer, fractions):
    s = shares(question, fractions)[list(api.QUESTIONS[question]).index(answer)]
    d = int(math.floor(9.0 * s + dither(key(question, answer), fractions)))
    return str(min(9, max(0, d)))


def block(fractions):
    lines = []
    for i, q in enumerate(ORDER):
        if asked(q, fractions):
            lines.append(LABELS[i] + " " + "".join(digit(q, a, fractions) for a in api.QUESTIONS[q]))
        else:
            lines.append(LABELS[i] + " -")
    return "\n".join(lines)


def field_value(text, label):
    """The rest of the first line of `text` that starts with `label` (after stripping), stripped; None if none."""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(label):
            return s[len(label):].strip()
    return None


def target_reply(request_text, fractions):
    """Each request names one question and one answer (lines "Question: <q>" and "Answer: <a>"). The target is:
    first line, one digit d = floor(9*share + u), at most 9, where share is the volunteers' share of that answer and
    u in [0, 1) is a fixed hash of (question, answer, the galaxy's 30 fractions), so over galaxies the expected digit
    is exactly 9*share; then ten lines "<L> <digits>", L = A..J in the order of api.QUESTIONS, one digit per answer
    by the same dithered rule (the asked answer's digit equals the first line). A question nobody was asked for
    this galaxy (fractions None) is written "<L> -" in the ten lines; if it is the question of the request, its
    first-line digit uses equal shares 1/k under the same rule. A request whose question/answer cannot be read from
    its text gets only the ten lines."""
    text = request_text or ""
    q_text = field_value(text, "Question:")
    a_text = field_value(text, "Answer:")
    if q_text and a_text:
        q = q_text.split()[0] if q_text.split() else ""
        a = a_text.split()[0] if a_text.split() else ""
        if q in api.QUESTIONS and a in api.QUESTIONS[q]:
            return digit(q, a, fractions) + "\n" + block(fractions)
    return block(fractions)
