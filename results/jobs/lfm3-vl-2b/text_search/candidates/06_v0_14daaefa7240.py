"""Each question is one call whose reply is a single letter: the answer one volunteer, picked at random, chose. The
value of an answer is the model's probability of its letter as the first token. That probability is the expected
value of "this volunteer chose it", which is the vote share the scorer wants. A greedy percentage gives only the
mode of the digits. Each question's values are divided by their sum and clipped.

Training target: for each question, a letter drawn in proportion to the volunteers' shares. The draw comes from a
fixed arithmetic hash of the question and the galaxy's fractions. Cross-entropy on such draws is an unbiased
estimate of cross-entropy on the soft vote shares, so P(letter) learns the share.

Walking the tree: follow an answer whose probability is above 0, or every answer if the call gave no probability at
all. With the stand-in model only the drawn letter has a probability, so training follows one simulated
volunteer's path (about 4 to 6 short requests, all of them questions that were really asked). When scoring, every
letter has a probability, so practically every question is asked (at most 10 short calls per galaxy).

e318f30f328a ran out of memory at batch 16 without checkpointing. Here batch 8 × accumulation 2 with gradient
checkpointing, at 320 px so arms and bars keep more pixels.
"""

import re

import dspy

from search import program_api as api

IDEA = ("Simulated volunteer: one letter per question over the tree, value = P(letter) (expected vote share), "
        "trained on hash-fixed draws in the volunteers' proportions; 320 px, batch 8x2 with checkpointing (OOM fix).")

CONFIG = {"image_size": 320, "lora_rank": 32, "train_vision": True, "lr": 0.0003, "batch_size": 8,
          "grad_accum": 2, "grad_checkpoint": True}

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
            read_any = any(v is not None for v in vals)
            for a, v in zip(answers, vals):
                if (not read_any) or (v is not None and v > 0):
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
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
    arithmetic hash of the question name and the galaxy's 30 fractions (no randomness; the same arguments always
    give the same letter), so over many galaxies each letter is written in the volunteers' proportions. For a
    question nobody was asked for this galaxy (fractions None), or whose shares sum to 0, the draw uses equal
    shares. A request with no known question line gets "A"."""
    q = question_in(request_text)
    if q is None:
        return "A"
    return LETTERS[drawn_index(q, fractions, shares_of(q, fractions))]
