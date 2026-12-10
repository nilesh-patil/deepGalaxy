"""Two calls per question (answers lettered in order and reversed), walking the question tree. Each call is
read through the probabilities of the first written letter, mapped back to the answers. The program takes the
plain mean of the two calls, then normalises per question and clips. Images are 256 px with a short prompt.

Training target: two lines. The first is one volunteer's answer letter, drawn from the vote shares with a
fixed hash; its probabilities estimate the share, and this is the token that is read. The second line gives
the volunteers' share of every answer as a whole percentage, labelled as on the request's gz_answers line
("A=20 B=70 C=10"). The best program so far added independent draws as extra supervision and gained (0.2220 to
0.2170). This one adds the exact share instead: a noise-free regression target on every image for about ten
text tokens. The share does not depend on the drawn letter, so the tail teaches the image-to-share mapping
directly, and the shared representation feeds the first letter. Scoring reads only the first token. Nothing
is fitted. Unread places stay empty."""

import re
import string

import dspy

from search import program_api as api

IDEA = "One fair drawn letter first, then the exact share of every answer written out ('B\\nA=20 B=70 C=10'): exact-label auxiliary supervision behind the read letter."

CONFIG = {'image_size': 256, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'batch_size': 16,
          'lr': 0.0002, 'warmup_steps': 20, 'augment': 'flip_rot90', 'grad_checkpoint': False}

QFIELD = "gz_question"
AFIELD = "gz_answers"
LETTERS = string.ascii_uppercase
TWO64 = 2 ** 64

QTEXT = {
    "smooth-or-featured": "smooth, featured or artifact?",
    "disk-edge-on": "edge-on disk?",
    "has-spiral-arms": "spiral arms?",
    "bar": "bar?",
    "bulge-size": "bulge size?",
    "something-odd": "anything odd?",
    "how-rounded": "how rounded?",
    "bulge-shape": "edge-on bulge shape?",
    "spiral-winding": "arm winding?",
    "spiral-arm-count": "number of arms?",
}

INSTRUCTIONS = ("Galaxy Zoo image. Reply with the letter one volunteer chose, then on a new line the percentage "
                "of volunteers choosing each letter.")


def ordered(q, flip):
    names = list(api.QUESTIONS[q])
    return names[::-1] if flip else names


def question_text(q):
    return q + " (" + QTEXT.get(q, q.replace("-", " ")) + ")"


def answers_line(q, flip):
    return "; ".join(LETTERS[i] + " = " + a.replace("-", " ") for i, a in enumerate(ordered(q, flip)))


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

    def read(self, q, image, flip):
        """30 values: this question's answers from the first letter of one call (mapped back, normalised)."""
        names = ordered(q, flip)
        opts = [LETTERS[i] for i in range(len(names))]
        reply = api.ask_probabilities(self.judge, image, opts, max_tokens=2,
                                      **{QFIELD: question_text(q), AFIELD: answers_line(q, flip)})
        t = table_of(reply)
        by_answer = {a: number(t.get(o)) for a, o in zip(names, opts)}
        return api.normalise(api.values({q: [by_answer[a] for a in api.QUESTIONS[q]]}))

    def forward(self, image):
        found, asked, todo = {}, set(), list(self.roots)
        while todo:
            q = todo.pop(0)
            if q in asked or q not in api.QUESTIONS:
                continue
            asked.add(q)
            both = api.mean([self.read(q, image, False), self.read(q, image, True)])
            vals = both[api.question_slice(q)]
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


def label_map(request_text):
    """{answer name with spaces: label} from the request's last "gz_answers:" line ("L = name; L = name; ...")."""
    lines = re.findall(r"gz_answers: ([^\n]*)", request_text)
    out = {}
    if lines:
        for part in lines[-1].split(";"):
            label, sep, name = part.strip().partition(" = ")
            if sep:
                out.setdefault(name.strip(), label.strip())
    return out


def target_reply(request_text, fractions):
    """The reply is two lines about the question named on the request's last "gz_question:" line.

    Line 1 is one capital letter: an answer drawn from the volunteers' shares for that question (fractions
    clipped to [0, 1] and divided by their sum), with a fixed hash of the request text and the galaxy's 30
    fractions, so the same arguments always give the same letter.
    Line 2 is "L=N L=N ...", one entry per answer sorted by label, where N is that answer's share as a whole
    percentage (rounded).
    Each answer is written as the letter that the request's last "gz_answers:" line ("A = name; ...", names
    with spaces for hyphens) gives it, or as the letter of its position in the question's usual order if it is
    not found there. For a question nobody was asked for this galaxy (fractions None), or whose fractions sum
    to 0, both the draw and line 2 use equal shares 1/k. A request naming no known question gets "A"."""
    names = re.findall(r"gz_question: ([A-Za-z0-9_-]+)", request_text)
    q = names[-1] if names else None
    if q not in api.QUESTIONS:
        return LETTERS[0]
    key = repr([None if v is None else round(v, 6) for v in fractions])
    shares = shares_of(q, fractions)
    labels = label_map(request_text)
    i = pick(unit(request_text + "|" + q + "|" + key), shares)
    first = labels.get(api.QUESTIONS[q][i].replace("-", " "), LETTERS[i])
    pairs = sorted((labels.get(a.replace("-", " "), LETTERS[j]), s)
                   for j, (a, s) in enumerate(zip(api.QUESTIONS[q], shares)))
    tail = " ".join(lab + "=" + str(int(round(100 * s))) for lab, s in pairs)
    return first + "\n" + tail
