"""Thirty short calls per galaxy, one per answer, walked along the question tree. Each call is read as the expected
value of the first written digit over the digit-token probabilities (0 = none of the volunteers asked, 9 = all of
them). The target is round(9 x share), as in the best candidate so far.

The change is how each request asks. The earlier request named its question only by a slug such as 'bar' or
'bulge-size'. Here each request states the question in plain words, as volunteers saw it. It also states who
was asked: the parent answers that lead to it, derived from api.FOLLOW_UP. That way the digit is read as a
share among a known subgroup. A small model can then use what it already knows about bars, bulges and spiral
arms instead of learning the meaning of each slug from scratch in 20 minutes.

This runs on the language side only, with the config of the best run. The earlier run with plain wording also
trained the vision tower and collapsed, so the two effects were confounded. Unasked questions stop after their
first answer, so they cost one training pair. The longer request costs some training throughput; this run
measures whether grounding is worth it.

A question's values are divided by their sum and clipped. A place where no digit had any probability stays
without a value."""

import math

import dspy

from search import program_api as api

IDEA = ("Best readout (30 expected digits, tree walk) with each request stating the question in plain words and "
        "which parent answers led volunteers to it (from api.FOLLOW_UP); language side only; 384 px, batch 16.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lora_rank': 16, 'lr': 0.0003, 'batch_size': 16,
          'warmup_steps': 30, 'augment': 'flip_rot90'}

DIGITS = [str(d) for d in range(10)]

WORDING = {
    'smooth-or-featured': "Is the galaxy simply smooth and rounded, does it show features or a disk, or is it a "
                          "star or artifact?",
    'disk-edge-on': "Could this be a disk viewed edge-on?",
    'has-spiral-arms': "Is there any sign of a spiral arm pattern?",
    'bar': "Is there a bar through the centre of the galaxy?",
    'bulge-size': "How prominent is the central bulge compared with the rest of the galaxy?",
    'something-odd': "Is there anything odd about the galaxy?",
    'how-rounded': "How rounded is the smooth galaxy: completely round, in between, or cigar-shaped?",
    'bulge-shape': "Does the edge-on disk have a bulge at its centre, and what shape is it?",
    'spiral-winding': "How tightly wound do the spiral arms appear?",
    'spiral-arm-count': "How many spiral arms are there?",
}


def parents():
    found = {}
    for (q, a), follow in api.FOLLOW_UP.items():
        for f in follow:
            found.setdefault(f, []).append((q, a))
    return found


def who_was_asked(question):
    if question == api.FIRST_QUESTION:
        return "Every volunteer was asked this."
    ways = parents().get(question, [])
    if not ways:
        return ""
    return ("It was asked of volunteers who answered " + " or ".join("'" + a + "' to '" + q + "'" for q, a in ways)
            + ".")


def marker(question, answer):
    return "[question=" + question + " answer=" + answer + "]"


def instruction(question, answer):
    return ("SDSS galaxy image. Galaxy Zoo question '" + question + "': " + WORDING.get(question, "") + " "
            + who_was_asked(question) + " Answers: " + ", ".join(api.QUESTIONS[question]) + ". Among the "
            "volunteers asked, how many chose '" + answer + "'? One digit, 0 none to 9 all; - if nobody was "
            "asked.\n" + marker(question, answer))


def key(question, answer):
    return question + "/" + answer


def expected_level(reply):
    """Expected value of the stated 0..9 scale (digit d = d/9 of the volunteers) over the digit-token
    probabilities, taken over the digits only; None where no digit has probability."""
    probs = reply
    if isinstance(reply, dict):
        for name in ("probabilities", "probs"):
            if isinstance(reply.get(name), dict):
                probs = reply[name]
    if not isinstance(probs, dict):
        return api.NO_VALUE
    clean = {}
    for k, v in probs.items():
        try:
            p = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(p) or p <= 0:
            continue
        name = str(k).strip()
        clean[name] = clean.get(name, 0.0) + p
    total, level = 0.0, 0.0
    for d in DIGITS:
        p = clean.get(d, 0.0)
        total += p
        level += p * int(d)
    if total <= 0:
        return api.NO_VALUE
    return level / total / 9.0


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, a)))
                    for q, a in api.ANSWERS}

    def read(self, question, image):
        answers = api.QUESTIONS[question]
        vals = []
        for i, a in enumerate(answers):
            try:
                reply = api.ask_probabilities(self.ask[key(question, a)], image, options=DIGITS + ["-"],
                                              max_tokens=1)
            except Exception:
                reply = None
            v = expected_level(reply)
            if v is None and i == 0:
                return [api.NO_VALUE] * len(answers)
            vals.append(v)
        return vals

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = self.read(q, image)
            found[q] = vals
            if any(v is not None for v in vals):
                for a in api.QUESTIONS[q]:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.clip(api.values(found)))))


def shares(question, fractions):
    """The volunteers' shares of one question (clipped, divided by their sum); None when nobody was asked it."""
    values = list(fractions[api.question_slice(question)])
    if not values or any(v is None for v in values):
        return None
    values = [min(1.0, max(0.0, float(v))) for v in values]
    total = sum(values)
    if total <= 0:
        return None
    return [v / total for v in values]


def target_reply(request_text, fractions):
    """Each request names one (question, answer) by its marker "[question=<q> answer=<a>]" in request_text. The
    target is the single digit round(9 x share), where share is the volunteers' share of that answer: 0 = none
    of those asked, 9 = all of them. When nobody was asked the question (its fractions are None), or the
    request names no answer, the target is "-"."""
    text = str(request_text or "")
    for q, a in api.ANSWERS:
        if marker(q, a) in text:
            s = shares(q, fractions)
            if s is None:
                return "-"
            return str(int(round(9 * s[api.QUESTIONS[q].index(a)])))
    return "-"
