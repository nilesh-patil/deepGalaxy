"""Two kinds of call per galaxy, combined by a plain mean of calls.

(1) One greedy call writing ten compact lines "<question>: N N ..." of whole percentages. It is trained on the
volunteers' true percentages, with '-' where nobody was asked the question.
(2) One call per question, walking the question tree. A shared predictor gets the question and its lettered
answers as input fields and is read through the probabilities of the answer letters. It is trained on one
volunteer's letter drawn from the vote shares, so the letter probabilities estimate the mean share.

Both kinds of request train one adapter (multi-task). The program takes the plain mean, place by place, of the
two readings (each normalised per question), over the readings that have a value there. It then normalises
per question and clips. The two readouts err differently: one is the written mode of exact labels, the other
the probability mean of noisy labels. Nothing is fitted. Unread places stay empty."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Multi-task adapter: plain mean of per-question drawn-letter probabilities and one greedy ten-line percentage reply trained on true fractions."

CONFIG = {'image_size': 320, 'lora_rank': 32, 'lora_layers': 'all', 'batch_size': 16, 'lr': 0.0002,
          'warmup_steps': 20, 'augment': 'flip_rot90'}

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

LETTER_INSTRUCTIONS = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo "
                       "volunteers. The gz_question line names one question the volunteers were asked, and the "
                       "gz_answers line lists its possible answers, each with a letter. Reply with the letter of the "
                       "answer a volunteer would choose for this galaxy, and nothing else.")

FULL_INSTRUCTIONS = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up "
                     "to ten questions about its shape. Write one line per question, in the order below, giving the "
                     "percentage of volunteers who chose each answer as whole numbers separated by spaces, in the order "
                     "of the answers listed; write '-' for each answer of a question nobody was asked. The questions "
                     "and their answers:\n" + "\n".join(q + ": " + " ".join(api.QUESTIONS[q]) for q in api.QUESTIONS))


def letters(q):
    return [LETTERS[i] for i in range(len(api.QUESTIONS[q]))]


def question_text(q):
    return q + " (" + QTEXT.get(q, q.replace("-", " ")) + ")"


def answers_line(q):
    return "; ".join(LETTERS[i] + " = " + a.replace("-", " ") for i, a in enumerate(api.QUESTIONS[q]))


def letter_signature():
    sig = api.GalaxyVotes.append(QFIELD, dspy.InputField(desc="the question asked"), type_=str)
    sig = sig.append(AFIELD, dspy.InputField(desc="its answers, each with a letter"), type_=str)
    return sig.with_instructions(LETTER_INSTRUCTIONS)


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


def parse_reply(text):
    found = {}
    for line in str(text).splitlines():
        m = re.match(r"\s*([A-Za-z0-9_-]+)\s*:\s*(.*)$", line)
        if not m:
            continue
        q = m.group(1)
        if q not in api.QUESTIONS or q in found:
            continue
        toks = m.group(2).split()
        if len(toks) != len(api.QUESTIONS[q]):
            continue
        found[q] = [int(t) / 100 if t.isdigit() else None for t in toks]
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.full = dspy.Predict(api.GalaxyVotes.with_instructions(FULL_INSTRUCTIONS))
        self.judge = dspy.Predict(letter_signature())
        seen = reachable()
        self.roots = [api.FIRST_QUESTION] + [q for q in api.QUESTIONS if q not in seen]

    def read(self, q, image):
        opts = letters(q)
        reply = api.ask_probabilities(self.judge, image, opts, max_tokens=2,
                                      **{QFIELD: question_text(q), AFIELD: answers_line(q)})
        t = table_of(reply)
        return [number(t.get(o)) for o in opts]

    def forward(self, image):
        whole = api.normalise(parse_reply(api.ask(self.full, image)))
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
        lettered = api.normalise(api.values(found))
        return api.result(api.clip(api.normalise(api.mean([whole, lettered]))))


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


def line_of(question, fractions):
    values = fractions[api.question_slice(question)]
    if any(v is None for v in values):
        return question + ": " + " ".join("-" for _ in api.QUESTIONS[question])
    return question + ": " + " ".join(str(int(round(100 * min(1.0, max(0.0, v))))) for v in values)


def target_reply(request_text, fractions):
    """Two kinds of request.

    A request with a "gz_question:" line gets one capital letter: the letter of one answer of the question named
    on its last such line, drawn from the volunteers' shares for that question (fractions clipped to [0, 1] and
    divided by their sum). The draw is a fixed hash of the request text and the 30 fractions, so the same
    arguments always give the same letter. For a question nobody was asked (fractions None), or whose fractions
    sum to 0, the draw uses equal shares 1/k. A "gz_question:" line naming no known question gets "A".

    Any other request (the full request) gets ten lines, one per question in the order of api.QUESTIONS:
    "<question>: N N ...". Each N is the fraction clipped to [0, 1] as a whole percentage, and each answer of a
    question nobody was asked (fractions None) is written as '-'."""
    names = re.findall(r"gz_question: ([A-Za-z0-9_-]+)", request_text)
    if not names:
        return "\n".join(line_of(q, fractions) for q in api.QUESTIONS)
    q = names[-1]
    if q not in api.QUESTIONS:
        return LETTERS[0]
    key = repr([None if v is None else round(v, 6) for v in fractions])
    i = pick(unit(request_text + "|" + q + "|" + key), shares_of(q, fractions))
    return LETTERS[i]
