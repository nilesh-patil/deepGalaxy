"""The ten-line request, read through four sampled replies (temperature 0.8, harness seeds) instead of one
greedy reply. Each reply is parsed by the standard parser and divided per question by its sum. The four
replies are averaged place by place (plain mean), normalised again and clipped. Averaging sampled replies
approximates the mean of the model's predictive distribution, which is what squared error rewards; greedy
digits give its mode. The adapter sees the image at 512 px, trains LoRA in the vision tower too (rank 32) and
uses free-angle rotations, since a galaxy's answers do not depend on its orientation. Targets are the
volunteers' percentages; a question nobody was asked is written as a bare "<question>: -" line."""

import dspy

from search import program_api as api

IDEA = "Ten-line single request, mean of 4 sampled replies; LoRA on vision+language at 512 px with free rotation augmentation."

CONFIG = {'image_size': 512, 'train_vision': True, 'lora_rank': 32, 'lr': 0.0001, 'batch_size': 4,
          'grad_accum': 2, 'augment': 'flip_rot'}

N_SAMPLES = 4
TEMPERATURE = 0.8

INSTRUCTIONS = (
    "Galaxy image from the Sloan Digital Sky Survey. Galaxy Zoo volunteers classified it by answering up to ten "
    "questions. Estimate, for every question, what percentage of the volunteers chose each answer. Reply with "
    "exactly the ten lines below, in this order, each N a whole number from 0 to 100, the numbers of one line "
    "adding up to 100. If no volunteer's earlier answers would have led to a question, write that line as "
    "'<question>: -'.\n" + "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        replies = api.ask_samples(self.predict, image, N_SAMPLES, temperature=TEMPERATURE)
        parsed = [api.normalise(api.parse(r)) for r in replies]
        if not parsed:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.mean(parsed))))


def shares(question, fractions):
    """The volunteers' shares of one question, or None when nobody was asked it (its fractions are None)."""
    values = fractions[api.question_slice(question)]
    if any(v is None for v in values):
        return None
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    if total <= 0:
        return None
    return [v / total for v in values]


def line(question, fractions):
    s = shares(question, fractions)
    if s is None:
        return question + ": -"
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], s))


def target_reply(request_text, fractions):
    """Every request of this program asks for the ten-line reply. The target is the ten lines
    "<question>: <answer>=N ...", in the order of api.QUESTIONS, where N is the volunteers' percentage for that answer
    rounded to a whole number. A question nobody was asked for this galaxy (its fractions are None) is written
    as the bare line "<question>: -", with no numbers. The request text is not needed, since every request is
    the same."""
    return "\n".join(line(q, fractions) for q in api.QUESTIONS)
