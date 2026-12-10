"""One call per question, walking the Galaxy Zoo decision tree (api.FOLLOW_UP) from api.FIRST_QUESTION. Each
request is the image, then an instruction naming that one question, its answers and its one-line format
(api.FORMAT_LINES). The reply is read with api.parse_question, divided by its sum and clipped. A follow-up question
is asked when the reply gave its parent answer a share above 0, or gave that answer no value. Questions not reached
stay without a value; the scorer puts 1/k there.

Why: each request is about one question, so the model answers it without writing nine other lines. Training pairs
come from the same walk, so the adapter is trained mostly on questions volunteers actually reached for that galaxy.
The replies are short, so training sequences and decoding are short too.

No optimisation step. No examples. The program carries no numbers of its own."""

import dspy

from search import program_api as api

IDEA = "One call per question walking the tree (follow answers with share > 0); short per-question requests and one-line targets, batch 16."

CONFIG = {'lora_rank': 16, 'lora_layers': 'all', 'lr': 0.0003, 'batch_size': 16, 'augment': 'flip_rot90'}

INTRO = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered questions "
         "about its shape. ")


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return (INTRO + f"This request is about the question '{question}', whose answers are: {answers}. "
            "Estimate what percentage of the volunteers who were asked this question chose each answer. "
            "Reply with exactly one line in this format, each N a whole number from 0 to 100, the numbers adding "
            "up to 100:\n" + api.FORMAT_LINES[question])


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = api.clip(api.normalise(api.parse_question(api.ask(self.ask[q], image), q)))
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.values(found))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    vals = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in vals):
        return [1.0 / k] * k
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    return [v / total for v in vals] if total > 0 else [1.0 / k] * k


def line(question, fractions):
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], shares(question, fractions)))


def question_of(request_text):
    """The question a request is about: the one whose format line appears in the request (the longest match)."""
    hits = [q for q in api.QUESTIONS if api.FORMAT_LINES[q] in request_text]
    if not hits:
        return None
    return max(hits, key=lambda q: len(api.FORMAT_LINES[q]))


def target_reply(request_text, fractions):
    """Every request of this program asks about one question, recognised by its format line from
    api.FORMAT_LINES in the request text. The target is that question's one line
    "<question>: <answer>=N ...", where N is the volunteers' percentage rounded to a whole number. If nobody was
    asked that question for this galaxy (its fractions are None), the line gives equal shares (100 split evenly,
    rounded). If the request names no known question (this does not happen in this program), the target is all ten
    lines in the same form, in the order of api.QUESTIONS."""
    q = question_of(request_text)
    if q is None:
        return "\n".join(line(x, fractions) for x in api.QUESTIONS)
    return line(q, fractions)
