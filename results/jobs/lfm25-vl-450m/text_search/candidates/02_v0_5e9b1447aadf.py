"""One request per galaxy asking for all ten questions in the ten-line format (the format the standard parser
reads). The adapter is trained on every galaxy's full ten-line answer, so each training pair carries all 30
targets at once and the 20 minutes of training see as many galaxies as possible.

At scoring time the model is sampled four times at temperature 1.0 (seeds set by the harness). The replies are
parsed, averaged place by place (plain mean), divided per question by their sum and clipped. A model trained
with cross-entropy spreads its probability over nearby percentages, so the mean of samples is a better estimate
of a vote fraction than the single greedy mode.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Single ten-line call per galaxy, trained on full ten-line targets; four temperature-1 samples averaged (mean of the trained model's reply distribution instead of its mode)."

CONFIG = {'lora_rank': 32, 'lr': 0.0003, 'augment': 'flip_rot90', 'warmup_steps': 30}

N_SAMPLES = 4

QUESTION_TEXT = {
    "smooth-or-featured": "smooth and rounded, or featured / a disk, or a star or artifact",
    "disk-edge-on": "is the disk seen edge-on",
    "has-spiral-arms": "is there a spiral arm pattern",
    "bar": "is there a bar through the centre",
    "bulge-size": "how prominent is the central bulge",
    "something-odd": "is there anything odd",
    "how-rounded": "how rounded is the smooth galaxy",
    "edge-on-bulge": "shape of the bulge of the edge-on disk",
    "spiral-winding": "how tightly wound are the arms",
    "spiral-arm-count": "how many spiral arms",
}


def instructions():
    lines = [f"- {q} ({QUESTION_TEXT.get(q, q)})" for q in api.QUESTIONS]
    fmt = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered these "
            "questions about it:\n" + "\n".join(lines) + "\nFor each question estimate what percentage of "
            "volunteers chose each answer. Reply with exactly these ten lines, each N a whole number from 0 to "
            "100, the numbers of a line adding up to 100:\n" + fmt)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.votes = dspy.Predict(api.GalaxyVotes.with_instructions(instructions()))

    def forward(self, image):
        try:
            replies = api.ask_samples(self.votes, image, n=N_SAMPLES, temperature=1.0)
        except Exception:
            replies = []
        parsed = [api.parse(r) for r in replies]
        if not parsed:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.mean(parsed))))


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
    """The ten lines this program's single request asks for, one per question in the order of api.QUESTIONS,
    each written "<question>: <answer>=N ..." with N the volunteers' percentage rounded to a whole number. A
    question nobody was asked for this galaxy (its fractions are None) gets equal shares (100 split evenly,
    rounded). The request text is not needed: every request of this program asks for the same ten lines."""
    return "\n".join(line(q, fractions) for q in api.QUESTIONS)
