"""Each question is one call whose reply is a single letter: the answer one volunteer, picked at random, chose. The
value of an answer is the model's probability of its letter as the first token. That probability is the expected
value of "this volunteer chose it". Each question's values are divided by their sum and clipped. Walking the tree
follows every answer whose probability is not 0 (or not read), as in the example file.

Training target: for each question, a letter drawn in proportion to the volunteers' shares. The draw comes from a
fixed hash of the question and the galaxy's 30 fractions; no randomness, and the same arguments always give the
same letter. Cross-entropy on such draws makes the letter probabilities estimate the expected vote shares, which
is what the readout reads. With the stand-in model the walk follows only the drawn answers, so each training galaxy
is one simulated volunteer's path through the tree (about 4-6 short requests), and almost no request asks an
unasked question. Which question and which letters are asked is on the 'question' and 'answers' input lines, so it
survives any later rewrite of the instructions. Requests are short (256 px, one token answered), so the batch is
large.
"""

import re

import dspy

from search import program_api as api

IDEA = ("Simulated volunteer: per-question call over the tree, reply = one answer letter, value = P(letter); "
        "trained on hash-fixed draws in the volunteers' proportions so P(letter) learns the vote share; 256 px.")

CONFIG = {"image_size": 256, "train_vision": True, "lr": 0.0003, "batch_size": 16}

LETTERS = "ABCDEF"
MODULUS = 2147483647


def nice(name):
    return name.replace("-", " ")


def parents(question):
    return [(pq, pa) for (pq, pa), follows in api.FOLLOW_UP.items() if question in follows]


def context(question):
    ps = parents(question)
    if not ps:
        return ""
    said = " or ".join(f"'{nice(a)}' to '{nice(p)}'" for p, a in ps)
    return f" This question was asked only of volunteers who had answered {said}."


def answer_list(question):
    return "; ".join(f"{LETTERS[i]} = {nice(a)}" for i, a in enumerate(api.QUESTIONS[question]))


def instructions(question):
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            f"Galaxy Zoo volunteers were asked '{nice(question)}'.{context(question)} Each volunteer chose exactly "
            "one of the answers on the 'answers' line; volunteers agree when the galaxy is clear and disagree when "
            "it is unclear. Imagine one volunteer, picked at random, looking at this image. Reply with only the "
            "letter of the answer that volunteer chose.")


def signature(question):
    return (api.GalaxyVotes.with_instructions(instructions(question))
            .append("question", dspy.InputField(desc="the question the volunteers were asked"), type_=str)
            .append("answers", dspy.InputField(desc="the possible answers, each with its letter"), type_=str))


def letter_value(probs, letter):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    p = probs.get(letter)
    if isinstance(p, (int, float)):
        return float(p)
    return api.NO_VALUE


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.per_question = {q: dspy.Predict(signature(q)) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            answers = api.QUESTIONS[q]
            letters = list(LETTERS[:len(answers)])
            probs = api.ask_probabilities(self.per_question[q], image, letters, max_tokens=2,
                                          question=q, answers=answer_list(q))
            vals = [letter_value(probs, l) for l in letters]
            found[q] = vals
            for a, v in zip(answers, vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP[(a and q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def question_in(request_text):
    found = re.findall(r"(?m)^question:\s*(\S+)\s*$", request_text or "")
    for name in reversed(found):
        if name in api.QUESTIONS:
            return name
    return None


def shares_of(question, fractions):
    values = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, float(v))) for v in values]
    s = sum(values)
    return [v / s for v in values] if s > 0 else [1.0 / k] * k


def unit(text):
    h = 7
    for ch in text:
        h = (h * 31 + ord(ch)) % MODULUS
    for step in range(3):
        h = (h * 48271 + 12345 + step) % MODULUS
    return h / MODULUS


def drawn_index(question, fractions, shares):
    key = question + "|" + ",".join("x" if v is None else "%.6f" % float(v) for v in fractions)
    u = unit(key)
    acc = 0.0
    for i, s in enumerate(shares):
        acc += s
        if u < acc:
            return i
    return len(shares) - 1


def target_reply(request_text, fractions):
    """Every request asks one question, named on its 'question: <id>' line, with the answers lettered A, B, ...
    in the order of api.QUESTIONS. It gets a single letter: one answer drawn in proportion to the volunteers'
    shares of that question (fractions clipped to [0, 1] and divided by their sum). The draw comes from a fixed
    arithmetic hash of the question name and the galaxy's 30 fractions (no randomness, the same arguments always
    give the same letter), so over many galaxies each letter is written in the volunteers' proportions. For a
    question nobody was asked for this galaxy (fractions None), or whose shares sum to 0, the draw uses equal
    shares. A request with no known question line gets "A"."""
    q = question_in(request_text)
    if q is None:
        return "A"
    shares = shares_of(q, fractions)
    return LETTERS[drawn_index(q, fractions, shares)]
