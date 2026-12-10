"""One call per question, asked only where the tree reaches it.

The first question is always asked. A follow-up is asked when the mean reply to its parent gave the leading
answer a share above 0. Each call's reply is one line in the question's standard format, giving whole
percentages among the volunteers who were asked. Three sampled replies at temperature 1.0 are read with the
standard per-question parser. Each is divided by its sum and clipped, and the three are averaged place by
place (the mean, not the mode, of what the model learned).

A question that is never reached, or whose replies are all unreadable, stays without a value. Training also
adapts the vision tower. The config uses LoRA rank 32, a lower learning rate, and free-angle rotations, since a
galaxy's votes do not depend on its orientation. A request names its question by a marker, so target_reply knows
which line to write."""

import dspy

from search import program_api as api

IDEA = ("Tree walk, one call per question, mean of 3 sampled one-line percentage replies; vision tower trained, "
        "LoRA rank 32, lr 1e-4, free rotations; 384 px tile.")

SAMPLES = 3

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lora_rank': 32, 'lr': 0.0001, 'train_vision': True,
          'augment': 'flip_rot', 'batch_size': 8}


def marker(question):
    return "[question=" + question + "]"


def instruction(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked the "
            "question '" + question + "' (answers: " + answers + "). Estimate the percentage of the volunteers "
            "asked who chose each answer. Reply with exactly one line in this format, each N a whole number from 0 "
            "to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question] + "\n" + marker(question))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q))) for q in api.QUESTIONS}

    def read(self, question, image):
        try:
            replies = api.ask_samples(self.ask[question], image, n=SAMPLES, temperature=1.0)
        except Exception:
            replies = []
        per = [api.clip(api.normalise(api.clip(api.values({question: api.parse_question(str(r or ""), question)}))))
               for r in replies]
        if not per:
            return [api.NO_VALUE] * len(api.QUESTIONS[question])
        return list(api.mean(per)[api.question_slice(question)])

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = self.read(q, image)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is not None and v > 0:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.values(found)))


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
    """Each request names one question by its marker "[question=<q>]" in request_text. The target is one line
    "<q>: <answer>=N ...", where N is the volunteers' share of each answer as a whole percentage, rounded. When
    nobody was asked that question (its fractions are None), or no question is named, the target is
    "<q>: none" (just "none" if no question is named). The parser reads that as no value, so the walk does not
    go further."""
    text = str(request_text or "")
    for q in api.QUESTIONS:
        if marker(q) in text:
            s = shares(q, fractions)
            if s is None:
                return q + ": none"
            return q + ": " + " ".join(a + "=" + str(int(round(100 * v))) for a, v in zip(api.QUESTIONS[q], s))
    return "none"
