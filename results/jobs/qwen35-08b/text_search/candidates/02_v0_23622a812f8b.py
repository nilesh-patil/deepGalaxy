"""One call per question, walking the question tree. A single shared predictor gets the question and its
lettered answers as input fields and replies with one letter. The model is read through the probabilities of
the answer letters (one probability per answer), normalised per question and clipped.

Training target: one volunteer's answer letter, drawn from the galaxy's vote shares for that question with a
fixed hash of the request text and the galaxy's fractions. Cross-entropy on such draws makes the letter
probabilities estimate the volunteers' shares (the conditional mean), which is what RMSE rewards. Greedy
written percentages would give the mode instead.

The tree walk follows every answer whose probability is above zero, or every answer when none could be read.
Under the trained model nearly every reachable question is asked. Under the stand-in only the drawn branch is
followed, so almost every training request is about a question that volunteers were asked. Nothing is fitted.
Unread places stay empty."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Per-question answer-letter probabilities, trained on letters drawn from the vote shares, so the read probabilities estimate the mean vote fraction; tree walk follows every answer with p>0."

CONFIG = {'image_size': 320, 'lora_rank': 16, 'batch_size': 16, 'lr': 0.0002, 'augment': 'flip_rot90'}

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
                "possible answers, each with a letter. Reply with the letter of the answer a volunteer would choose for "
                "this galaxy, and nothing else.")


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
    """The reply is one capital letter, the letter of one answer of the question named on the request's last
    "gz_question:" line. The answer is drawn from the volunteers' shares for that question: their fractions,
    clipped to [0, 1] and divided by their sum. The draw is a fixed hash of the request text and the galaxy's 30
    fractions, so the same arguments always give the same letter, and over many galaxies the letters come out
    in the volunteers' proportions. For a question nobody was asked for this galaxy (fractions None), or whose
    fractions sum to 0, the draw uses equal shares 1/k. A request naming no known question gets "A"."""
    names = re.findall(r"gz_question: ([A-Za-z0-9_-]+)", request_text)
    q = names[-1] if names else None
    if q not in api.QUESTIONS:
        return LETTERS[0]
    key = repr([None if v is None else round(v, 6) for v in fractions])
    i = pick(unit(request_text + "|" + q + "|" + key), shares_of(q, fractions))
    return LETTERS[i]
