"""One call per question (all ten in parallel, since questions nobody was asked are not scored), each asking
for one line of whole percentages. The request has no examples, so training pairs stay short.

Unlike the given candidate, the config also trains the vision encoder (train_vision) and uses a larger LoRA rank
and learning rate. With ten pairs per galaxy, each about one question, the adapter can learn image features
specific to each question (arms, bars, edge-on disks) that a frozen 450M vision tower may not separate.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Ten per-question percentage calls, adapter trained with the vision tower unfrozen and a larger LoRA (rank 32, lr 3e-4)."

CONFIG = {'lora_rank': 32, 'lr': 0.0003, 'train_vision': True, 'batch_size': 8, 'augment': 'flip_rot90'}

QUESTION_TEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk, or does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{text}' The answers were: {answers}. Look closely at this particular galaxy and estimate what "
            "percentage of volunteers chose each answer. Answer with exactly one line in this format, each N a "
            "whole number from 0 to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question])


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        lm = api.lm()
        questions = list(api.QUESTIONS)

        def run(q):
            with dspy.context(lm=lm):
                try:
                    vals = api.parse_question(api.ask(self.ask[q], image), q)
                except Exception:
                    vals = [api.NO_VALUE] * len(api.QUESTIONS[q])
            return q, vals

        with ThreadPoolExecutor(max_workers=len(questions)) as ex:
            found = dict(ex.map(run, questions))
        return api.result(api.clip(api.normalise(api.values(found))))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def line(question, fractions):
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], shares(question, fractions)))


def target_reply(request_text, fractions):
    """The one line each of this program's requests asks for. The question is the one whose answer format
    (api.FORMAT_LINES) appears in the request, and the line is written "<question>: <answer>=N ..." with N the
    volunteers' percentage rounded to a whole number. A question nobody was asked for this galaxy (its
    fractions are None) gets equal shares (100 split evenly, rounded). A request that names no single question
    (none here) gets the ten lines of all questions in the same form."""
    named = [q for q in api.QUESTIONS if api.FORMAT_LINES[q] in request_text]
    if len(named) == 1:
        return line(named[0], fractions)
    return "\n".join(line(q, fractions) for q in api.QUESTIONS)
