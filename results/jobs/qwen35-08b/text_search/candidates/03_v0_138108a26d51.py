"""One request per galaxy. The model writes ten short lines, one per question in the order of api.QUESTIONS:
"<question>: N N ...". Each N is a whole percentage, in the order of that question's answers; '-' marks an
answer of a question nobody was asked.

The model is trained on the volunteers' own percentages, one training pair per galaxy, so a 20-minute run sees
many distinct galaxies. Greedy decoding of a cross-entropy-trained number gives roughly its mode. Instead six
replies are sampled at temperature 1 from the trained distribution, and their plain mean, place by place over
the replies that gave a value, estimates its mean, which is what RMSE rewards.

A short parser of its own reads the lines. Each reply is normalised per question, the mean is taken and
normalised per question again, and the values are clipped. Nothing is fitted. Unread places stay empty."""

import re

import dspy

from search import program_api as api

IDEA = "One call, compact ten-line percentages trained on true vote fractions; plain mean of 6 temperature-1 samples estimates the conditional mean instead of the greedy mode."

CONFIG = {'image_size': 384, 'lora_rank': 32, 'batch_size': 8, 'lr': 0.0002, 'augment': 'flip_rot90'}

N_SAMPLES = 6
TEMPERATURE = 1.0

INSTRUCTIONS = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to "
                "ten questions about its shape. Write one line per question, in the order below, giving the percentage "
                "of volunteers who chose each answer as whole numbers separated by spaces, in the order of the answers "
                "listed; write '-' for each answer of a question nobody was asked. The questions and their answers:\n"
                + "\n".join(q + ": " + " ".join(api.QUESTIONS[q]) for q in api.QUESTIONS))


def parse_reply(text):
    found = {}
    for line in str(text).splitlines():
        m = re.match(r"\s*([A-Za-z0-9_-]+)\s*:\s*(.*)$", line)
        if not m:
            continue
        q = m.group(1)
        if q not in api.QUESTIONS or q in found:
            continue
        toks = m.group(2).split()
        if len(toks) != len(api.QUESTIONS[q]):
            continue
        found[q] = [int(t) / 100 if t.isdigit() else None for t in toks]
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.full = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        replies = api.ask_samples(self.full, image, N_SAMPLES, temperature=TEMPERATURE)
        readings = [api.normalise(parse_reply(r)) for r in replies]
        return api.result(api.clip(api.normalise(api.mean(readings))))


# --- training target -----------------------------------------------------------------------------------------

def line_of(question, fractions):
    values = fractions[api.question_slice(question)]
    if any(v is None for v in values):
        return question + ": " + " ".join("-" for _ in api.QUESTIONS[question])
    return question + ": " + " ".join(str(int(round(100 * min(1.0, max(0.0, v))))) for v in values)


def target_reply(request_text, fractions):
    """Whatever the request, the reply is ten lines, one per question in the order of api.QUESTIONS:
    "<question>: N N ...". Each N is the volunteers' fraction for that answer, clipped to [0, 1] and written as a
    whole percentage (rounded, not renormalised). For a question nobody was asked for this galaxy (fractions
    None), each of its answers is written as '-'."""
    return "\n".join(line_of(q, fractions) for q in api.QUESTIONS)
