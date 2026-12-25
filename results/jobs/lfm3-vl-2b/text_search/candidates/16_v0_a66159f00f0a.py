"""Each question is asked of three numbered volunteers ('volunteer: 1', '2', '3' on an input line), one call each.
The reply is a single letter: the answer that volunteer chose. The value of an answer is the plain mean over the
three calls of the model's probability of its letter as the first token, which is the expected vote share. Each
question's values are divided by their sum and clipped.

14daaefa7240 trained on one hash-drawn letter per question and galaxy and collapsed to a constant: a single draw
is a very noisy label for one galaxy. Here every galaxy gives three independent draws per question. They are fixed
by a hash of the question, the volunteer number and the fractions. The image and the instruction are the same for
the three, so the model cannot tell them apart and is pushed toward their mixture, the vote shares. Unlike a digit,
a letter's probability reads a whole question's distribution in one call, so the per-question signal is complete.

Walking the tree: follow an answer whose mean probability is above 0, or every answer if nothing was read. With
the stand-in model this follows the answers any of the three simulated volunteers chose, so training stays on
questions that were really asked. When scoring, practically every question is asked: 30 short calls per galaxy,
as many as 8a9bb5e74dc9, which scored in 433 s at 224 px.

The config is 256 px, vision LoRA, batch 16 with checkpointing, lr 3e-4.
"""

import re

import dspy

from search import program_api as api

IDEA = ("Simulated volunteer panel: per question three calls ('volunteer: 1..3'), each one hash-drawn answer letter, "
        "value = mean P(letter) (expected vote share); three draws per question cut label noise; 256 px vision LoRA.")

CONFIG = {"image_size": 256, "lora_rank": 32, "train_vision": True, "lr": 0.0003, "batch_size": 16,
          "grad_checkpoint": True, "warmup_steps": 30}

LETTERS = "ABCDEF"
PANEL = ("1", "2", "3")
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
    return f" Asked only of volunteers who had answered {said}."


def answer_list(question):
    return "; ".join(f"{LETTERS[i]} = {nice(a)}" for i, a in enumerate(api.QUESTIONS[question]))


def instructions(question):
    return ("Galaxy image from the Sloan Digital Sky Survey, galaxy at the centre. Galaxy Zoo volunteers were asked "
            f"'{nice(question)}'.{context(question)} Each volunteer chose one of the answers on the 'answers' line; "
            "they agree when the galaxy is clear and disagree when it is unclear. The volunteer on the 'volunteer' "
            "line was picked at random. Reply with only the letter of the answer that volunteer chose.")


def signature(question):
    return (api.GalaxyVotes.with_instructions(instructions(question))
            .append("question", dspy.InputField(desc="the question the volunteers were asked"), type_=str)
            .append("answers", dspy.InputField(desc="the possible answers, each with its letter"), type_=str)
            .append("volunteer", dspy.InputField(desc="which randomly picked volunteer"), type_=str))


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
            calls = []
            for n in PANEL:
                probs = api.ask_probabilities(self.per_question[q], image, letters, max_tokens=2,
                                              question=q, answers=answer_list(q), volunteer=n)
                calls.append([letter_value(probs, l) for l in letters])
            vals = api.mean(calls)
            found[q] = vals
            read_any = any(v is not None for v in vals)
            for a, v in zip(answers, vals):
                if (not read_any) or (v is not None and v > 0):
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def field(request_text, name):
    found = re.findall(r"(?mi)^\s*" + name + r"\s*:\s*(\S+)\s*$", request_text or "")
    return found[-1].strip("'\"") if found else None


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


def drawn_index(question, volunteer, fractions, shares):
    key = question + "|" + volunteer + "|" + ",".join("x" if v is None else "%.6f" % float(v) for v in fractions)
    u = unit(key)
    acc = 0.0
    for i, s in enumerate(shares):
        acc += s
        if u < acc:
            return i
    return len(shares) - 1


def target_reply(request_text, fractions):
    """Every request asks one question, named on its 'question: <id>' line, of one numbered volunteer, named on
    its 'volunteer: <n>' line, with the answers lettered A, B, ... in the order of api.QUESTIONS. It gets a single
    letter: one answer drawn in proportion to the volunteers' shares of that question (fractions clipped to [0, 1]
    and divided by their sum). The draw comes from a fixed arithmetic hash of the question name, the volunteer
    number and the galaxy's 30 fractions. There is no randomness, the same arguments always give the same letter,
    and different volunteers give independent draws. For a question nobody was asked for this galaxy (fractions
    None), or whose shares sum to 0, the draw uses equal shares. A request with no known question line gets "A";
    a request with no volunteer line is drawn as volunteer "1"."""
    q = field(request_text, "question")
    if q not in api.QUESTIONS:
        return "A"
    n = field(request_text, "volunteer") or "1"
    return LETTERS[drawn_index(q, n, fractions, shares_of(q, fractions))]
