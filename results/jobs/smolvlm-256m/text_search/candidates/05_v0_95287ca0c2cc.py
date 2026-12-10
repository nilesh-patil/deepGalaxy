"""One call per question (all ten, so no place is left without a value). Each reply is one option letter, and the
value of each answer is the model's probability for that answer's letter.

Why: RMSE is minimised by the conditional mean of the vote share. If a cross-entropy model's one-token target is
the answer of ONE volunteer, drawn so that across galaxies answer a is the target with probability equal to its
vote share, then the model's probability for letter a converges to E[share_a | image]. This is calibrated soft-label
training with hard one-token targets. The readout is the expected value of the indicator "this volunteer chose a"
over the letter-token probabilities. It is noise-free (no sampling) and needs no quantisation: no ninths, no
percentages, and no greedy mode bias. The earlier per-answer digit candidate needed about 18 calls per galaxy and
still left 40% of the places empty; this needs exactly 10 and leaves none.

target_reply draws the "volunteer" without randomness. A fixed hash of (question name, the galaxy's 30 fractions)
gives a number u in [0, 1). The target is the answer whose cumulative share interval contains u. For a given galaxy
this is always the same letter, but across galaxies u is spread evenly, independent of the image.

Read-out: per question, the probabilities of its option letters (an option the returned probabilities do not list
carries probability 0 in the expected value); each question divided by its sum; clipped. A question whose
probabilities could not be read at all stays without a value.

Config: vision tower LoRA-trained too (SigLIP never saw faint SDSS galaxies), 512 px (one 64-token image), and
arbitrary rotations (galaxies have no orientation). Batch 16 keeps the vision backward pass within the L4."""

import math

import dspy

from search import program_api as api

IDEA = ("One call per question (all ten, none missing): reply = one option letter, value = the letter-token "
        "probability; trained on a deterministically dithered single volunteer's answer so probabilities -> mean shares.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 512}}, 'train_vision': True, 'lora_rank': 32,
          'lr': 0.0005, 'batch_size': 16, 'warmup_steps': 30, 'augment': 'flip_rot'}

LETTERS = "ABCDEFGHIJ"


def letters_of(question):
    return [LETTERS[i] for i in range(len(api.QUESTIONS[question]))]


def instructions(question):
    opts = ", ".join(LETTERS[i] + " = " + a for i, a in enumerate(api.QUESTIONS[question]))
    return ("Question: " + question + "\n"
            "Galaxy Zoo volunteers were asked '" + question + "' about this SDSS galaxy. Options: " + opts + ".\n"
            "Reply with one letter: the option a volunteer chose.")


def token_probs(reply, options):
    """Probabilities of the option tokens in what api.ask_probabilities returned (keys stripped; log probabilities
    turned into probabilities; a token listed twice, e.g. 'A' and ' A', summed)."""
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
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def question_values(self, question, image):
        opts = letters_of(question)
        try:
            reply = api.ask_probabilities(self.ask[question], image, opts, max_tokens=1)
        except Exception:
            return [api.NO_VALUE] * len(opts)
        probs = token_probs(reply, opts)
        if not probs or sum(probs.values()) <= 0:
            return [api.NO_VALUE] * len(opts)
        return [probs.get(o, 0.0) for o in opts]

    def forward(self, image):
        found = {q: self.question_values(q, image) for q in api.QUESTIONS}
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


def pick(question, fractions):
    s = shares(question, fractions)
    u = dither(question, fractions)
    acc = 0.0
    for i, v in enumerate(s):
        acc += v
        if u < acc:
            return i
    return len(s) - 1


def asked_question(request_text):
    for line in (request_text or "").splitlines():
        s = line.strip()
        if s.startswith("Question:"):
            words = s[len("Question:"):].split()
            if words and words[0] in api.QUESTIONS:
                return words[0]
    return None


def target_reply(request_text, fractions):
    """Each request names one question (its line "Question: <q>"). The target is one letter (A = the question's
    first answer, B = the second, ...): the answer whose interval of cumulative vote shares, in the order of the
    question's answers, contains u. u in [0, 1) is a fixed hash of the question name and the galaxy's 30 fractions,
    the same on every call, spread evenly across galaxies. Over the training set, answer a is therefore the target
    with probability equal to its share. A question nobody was asked for this galaxy (fractions None) uses equal
    shares, so its letter is spread evenly over its options. A request whose question cannot be read from its text
    gets ten lines "<question>: <letter>", one per question in the order of api.QUESTIONS, by the same rule."""
    q = asked_question(request_text)
    if q is not None:
        return LETTERS[pick(q, fractions)]
    return "\n".join(qq + ": " + LETTERS[pick(qq, fractions)] for qq in api.QUESTIONS)
