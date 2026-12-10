"""One call per galaxy, a ten-line style reply. The target writes only the lines of questions the galaxy's
volunteers were asked, so the model also learns the question tree, and an unasked question simply has no line.

Cross-entropy training on rounded percentages learns a distribution over each number's digits. Greedy decoding
reads that distribution's mode, but RMSE rewards its mean. So the program draws five sampled replies at
temperature 1.0 and takes their plain mean, place by place, over the replies that wrote that place.

Each reply is read by the standard parser, its questions divided by their sums, and the values clipped. The
image is one 384 px tile (no splitting), which keeps a training pair short and lets 20 minutes of training see
many more galaxies."""

import dspy

from search import program_api as api

IDEA = ("Single call whose reply lists only the questions volunteers were asked; trained on rounded "
        "percentages; mean of 5 sampled replies at T=1 reads the learned mean instead of the mode; 384 px tile.")

SAMPLES = 5

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 384}}, 'lora_rank': 16, 'lr': 0.0002, 'batch_size': 8,
          'augment': 'flip_rot90'}

INSTRUCTION = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered "
               "questions about its shape; a later question was asked only of the volunteers whose earlier answer "
               "led to it. For each question the volunteers were asked, write the percentage of them who chose "
               "each answer: one line per question, in the order below, each N a whole number from 0 to 100, the "
               "numbers on a line adding up to 100. Leave out the line of a question nobody would have been "
               "asked. Write nothing else. The lines:\n")


def format_block():
    return "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTION + format_block()))

    def forward(self, image):
        try:
            replies = api.ask_samples(self.predict, image, n=SAMPLES, temperature=1.0)
        except Exception:
            replies = []
        per = [api.clip(api.normalise(api.clip(api.parse(str(r or ""))))) for r in replies]
        if not per:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.mean(per)))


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
    """Every request of this program asks for the question lines. The target writes, in the order of the
    questions, one line "<question>: <answer>=N ..." for each question the galaxy's volunteers were asked. N is
    the volunteers' share as a whole percentage, rounded. A question nobody was asked (its fractions are None)
    gets no line at all: the target leaves it out. request_text is not needed, since there is only one kind of
    request."""
    lines = []
    for q in api.QUESTIONS:
        s = shares(q, fractions)
        if s is None:
            continue
        lines.append(q + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                         for a, v in zip(api.QUESTIONS[q], s)))
    return "\n".join(lines)
