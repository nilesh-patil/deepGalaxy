"""One call per question, walking the question tree. A single shared predictor gets the question and its
lettered answers as input fields. The model is read through the probabilities of the first written letter
(one probability per answer), normalised per question and clipped.

Training target: eight answer letters separated by spaces. Each is one volunteer's answer, drawn independently
from the galaxy's vote shares for that question with a fixed hash of the request text, the fractions and the
draw's position. The first letter's cross-entropy alone already makes its probabilities estimate the shares.
The seven further letters are further independent draws, and their ideal conditional probability is the same
share. They add supervision on the same image for a few tokens each, so the per-image label noise of a single
drawn letter (the best program so far) falls about eightfold at almost no cost in steps. At scoring only the
first token is read (max 2 new tokens), so scoring costs the same as before.

The tree walk follows every answer whose probability is above zero, or every answer when none could be read.
Nothing is fitted. Unread places stay empty."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Best per-question drawn-letter program, but trained on eight independent volunteer draws per request ('A B A A ...'): soft-label supervision per image at a few tokens' cost; first-token probabilities read."

CONFIG = {'image_size': 320, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'batch_size': 16,
          'lr': 0.0002, 'warmup_steps': 20, 'augment': 'flip_rot90', 'grad_checkpoint': False}

N_DRAWS = 8
QFIELD = "gz_question"
AFIELD = "gz_answers"
LETTERS = string.ascii_uppercase
TWO64 = 2 ** 64

QTEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, or does it have features or a disk, or is it a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar through the centre?",
    "bulge-size": "How prominent is the central bulge?",
    "something-odd": "Is there anything odd about the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "bulge-shape": "Does the edge-on galaxy have a bulge, and what shape?",
    "spiral-winding": "How tightly wound are the spiral arms?",
    "spiral-arm-count": "How many spiral arms are there?",
}

INSTRUCTIONS = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "
                "The gz_question line names one question the volunteers were asked, and the gz_answers line lists its "
                "possible answers, each with a letter. Reply with the letters of the answers chosen by eight "
                "volunteers for this galaxy, one letter per volunteer, separated by spaces, and nothing else.")


def letters(q):
    return [LETTERS[i] for i in range(len(api.QUESTIONS[q]))]


def question_text(q):
    return q + " (" + QTEXT.get(q, q.replace("-", " ")) + ")"


def answers_line(q):
    return "; ".join(LETTERS[i] + " = " + a.replace("-", " ") for i, a in enumerate(api.QUESTIONS[q]))


def signature():
    sig = api.GalaxyVotes.append(QFIELD, dspy.InputField(desc="the question asked"), type_=str)
    sig = sig.append(AFIELD, dspy.InputField(desc="its answers, each with a letter"), type_=str)
    return sig.with_instructions(INSTRUCTIONS)


def reachable():
    seen, todo = [], [api.FIRST_QUESTION]
    while todo:
        q = todo.pop(0)
        if q in seen or q not in api.QUESTIONS:
            continue
        seen.append(q)
        for a in api.QUESTIONS[q]:
            todo += list(api.FOLLOW_UP.get((q, a), ()))
    return seen


def table_of(reply):
    t = reply if isinstance(reply, dict) else {}
    for name in ("probabilities", "probs"):
        if isinstance(t.get(name), dict):
            t = t[name]
    return t


def number(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
        return float(v)
    return None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.judge = dspy.Predict(signature())
        seen = reachable()
        self.roots = [api.FIRST_QUESTION] + [q for q in api.QUESTIONS if q not in seen]

    def read(self, q, image):
        opts = letters(q)
        reply = api.ask_probabilities(self.judge, image, opts, max_tokens=2,
                                      **{QFIELD: question_text(q), AFIELD: answers_line(q)})
        t = table_of(reply)
        return [number(t.get(o)) for o in opts]

    def forward(self, image):
        found, asked, todo = {}, set(), list(self.roots)
        while todo:
            q = todo.pop(0)
            if q in asked or q not in api.QUESTIONS:
                continue
            asked.add(q)
            vals = self.read(q, image)
            found[q] = vals
            none_read = all(v is None for v in vals)
            for a, v in zip(api.QUESTIONS[q], vals):
                if none_read or (v is not None and v > 0):
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


# --- training target -----------------------------------------------------------------------------------------

def shares_of(question, fractions):
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def unit(text):
    """A fixed number in [0, 1) from a text (FNV-1a with a final mix); the same text always gives the same number."""
    h = 1469598103934665603
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 1099511628211) % TWO64
    h ^= h >> 33
    h = (h * 0xff51afd7ed558ccd) % TWO64
    h ^= h >> 33
    return h / TWO64


def pick(u, shares):
    total = 0.0
    for i, s in enumerate(shares):
        total += s
        if u < total:
            return i
    return len(shares) - 1


def target_reply(request_text, fractions):
    """The reply is eight capital letters separated by single spaces. Each is the letter of one answer of the
    question named on the request's last "gz_question:" line, drawn independently from the volunteers' shares
    for that question: their fractions clipped to [0, 1] and divided by their sum. Each draw is a fixed hash of
    the request text, the galaxy's 30 fractions and the draw's position (0 to 7), so the same arguments always
    give the same eight letters, and over many galaxies every position comes out in the volunteers' proportions.
    For a question nobody was asked for this galaxy (fractions None), or whose fractions sum to 0, the draws use
    equal shares 1/k. A request naming no known question gets "A"."""
    names = re.findall(r"gz_question: ([A-Za-z0-9_-]+)", request_text)
    q = names[-1] if names else None
    if q not in api.QUESTIONS:
        return LETTERS[0]
    key = repr([None if v is None else round(v, 6) for v in fractions])
    shares = shares_of(q, fractions)
    base = request_text + "|" + q + "|" + key + "|"
    return " ".join(LETTERS[pick(unit(base + str(j)), shares)] for j in range(N_DRAWS))
