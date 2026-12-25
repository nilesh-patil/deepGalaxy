"""Each question is asked of three numbered volunteers ('volunteer: 1', '2', '3' on an input line), one call each.
The reply is a single letter: the answer that volunteer chose. The value of an answer is the plain mean over the
three calls of the model's probability of its letter as the first token. Each question's values are divided by
their sum and clipped. The program is a66159f00f0a's (0.2390, the best so far).

What changes is the training rule. a66159f00f0a drew the three volunteers' letters independently. Three
independent draws of a 70/25/5 question often give three times the same letter, so each galaxy's label is very
noisy. Here the draws are stratified (systematic sampling). One hash h in [0, 1) is fixed per question and galaxy.
Volunteer i (0-based) takes the answer at u = (i + h) / 3 on the cumulative shares. Over h the three letters are
still exactly unbiased: the mean over volunteers of P(letter) has the vote share as its expectation. For each
galaxy, though, their mixture is within 1/3 of the shares, not just right on average.

Volunteer 1 is then the "low quantile" volunteer and volunteer 3 the "high" one. The model may learn
volunteer-specific answers, and the plain mean of the three still reads the share.
"""

import re

import dspy

from search import program_api as api

IDEA = ("Volunteer panel (3 calls per question, P(letter), mean) trained on STRATIFIED draws u=(i+h)/3 instead of "
        "independent ones: unbiased and within 1/3 of the shares per galaxy; a66159f00f0a's 256 px config.")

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
            "line is one of a small panel. Reply with only the letter of the answer that volunteer chose.")


def signature(question):
    return (api.GalaxyVotes.with_instructions(instructions(question))
            .append("question", dspy.InputField(desc="the question the volunteers were asked"), type_=str)
            .append("answers", dspy.InputField(desc="the possible answers, each with its letter"), type_=str)
            .append("volunteer", dspy.InputField(desc="which volunteer of the panel"), type_=str))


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


def stratified_index(question, volunteer, fractions, shares):
    key = question + "|" + ",".join("x" if v is None else "%.6f" % float(v) for v in fractions)
    h = unit(key)
    i = PANEL.index(volunteer) if volunteer in PANEL else 0
    u = (i + h) / len(PANEL)
    acc = 0.0
    for j, s in enumerate(shares):
        acc += s
        if u < acc:
            return j
    return len(shares) - 1


def target_reply(request_text, fractions):
    """Every request asks one question, named on its 'question: <id>' line, of one panel volunteer, named on its
    'volunteer: <n>' line (n = 1, 2, 3), with the answers lettered A, B, ... in the order of api.QUESTIONS. It gets
    a single letter, a stratified draw from the volunteers' shares of that question (fractions clipped to [0, 1]
    and divided by their sum). One number h in [0, 1) comes from a fixed arithmetic hash of the question name and
    the galaxy's 30 fractions. Volunteer n takes the answer whose cumulative share interval holds
    u = (n - 1 + h) / 3. There is no randomness, and the same arguments always give the same letter. Over galaxies,
    each volunteer-averaged letter is in the volunteers' proportions. For a question nobody was asked for this
    galaxy (fractions None), or whose shares sum to 0, the draw uses equal shares 1/k. A request with no known
    question line gets "A"; a request with no known volunteer line is drawn as volunteer "1"."""
    q = field(request_text, "question")
    if q not in api.QUESTIONS:
        return "A"
    n = field(request_text, "volunteer") or "1"
    return LETTERS[stratified_index(q, n, fractions, shares_of(q, fractions))]
