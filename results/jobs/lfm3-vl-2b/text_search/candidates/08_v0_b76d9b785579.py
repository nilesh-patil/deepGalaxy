"""One call per question, asked only where the tree reaches it. The reply is one short line of whole percentages,
"smooth=70 featured-or-disk=25 artifact=5", read with api.parse_question, divided by the sum and clipped. The
question is named on a 'question' input line, which the training rule reads.

Each request is about one question with its parent context, so the adapter learns ten small, focused mappings
instead of one long reply. In 613f54e52c02's long reply, early mistakes could shift the later lines.

The walk follows every answer whose value is unread or above 0. With the stand-in model, an answer rounded to 0%
(no volunteer) is not followed, so training is spent only on questions that were really asked. When scoring,
an answer the model puts at 0% leaves its follow-ups to the scorer's 1/k. At most 10 short calls per galaxy.
Trained at 256 px, batch 8, so the 1200 s clock covers many images.
"""

import re

import dspy

from search import program_api as api

IDEA = ("One short greedy percentage line per question, walking the tree (follow answers >0), question named on an "
        "input line; 256 px, batch 8 with checkpointing, vision LoRA, lr 3e-4.")

CONFIG = {"image_size": 256, "lora_rank": 32, "train_vision": True, "lr": 0.0003, "batch_size": 8,
          "grad_accum": 1, "grad_checkpoint": True}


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


def answer_format(question):
    return " ".join(f"{a}=N" for a in api.QUESTIONS[question])


def instructions(question):
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            f"Galaxy Zoo volunteers were asked '{nice(question)}'.{context(question)} Estimate what percentage of "
            "the volunteers asked this question chose each answer. Reply with exactly one line in this format, "
            "each N a whole number from 0 to 100, the numbers adding up to 100:\n" + answer_format(question))


def signature(question):
    return api.GalaxyVotes.with_instructions(instructions(question)).append(
        "question", dspy.InputField(desc="the question the volunteers were asked"), type_=str)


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
            vals = api.parse_question(str(api.ask(self.per_question[q], image, question=q) or ""), q)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def question_in(request_text):
    found = re.findall(r"(?m)^question:\s*(\S+)\s*$", request_text or "")
    for name in reversed(found):
        if name in api.QUESTIONS:
            return name
    return None


def share_numbers(question, fractions):
    values = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [int(round(100.0 / k))] * k
    return [int(round(100.0 * min(1.0, max(0.0, float(v))))) for v in values]


def answer_line(question, fractions):
    return " ".join(a + "=" + str(n) for a, n in zip(api.QUESTIONS[question], share_numbers(question, fractions)))


def target_reply(request_text, fractions):
    """Every request asks one question, named on its 'question: <id>' line. It gets one line
    "<answer>=N <answer>=N ..." over that question's answers in api.QUESTIONS order, with N the whole percentage
    of volunteers (the fraction clipped to [0, 1] and rounded). For a question nobody was asked for this galaxy
    (its fractions None), the line has equal shares: N = round(100 / k) for each of its k answers. A request with
    no known question line gets all ten lines "<question>: <answer>=N ..." in api.QUESTIONS order, by the same
    rule."""
    q = question_in(request_text)
    if q is None:
        return "\n".join(qq + ": " + answer_line(qq, fractions) for qq in api.QUESTIONS)
    return answer_line(q, fractions)
