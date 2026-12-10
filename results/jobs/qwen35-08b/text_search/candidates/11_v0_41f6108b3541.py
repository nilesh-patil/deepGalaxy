"""One request per galaxy, read greedily. The model writes ten short lines, one per question in the order of
api.QUESTIONS: "<question>: N N ...". Each N is a whole percentage, in the order of that question's answers;
'-' marks an answer of a question nobody was asked.

The model is trained on the volunteers' own percentages, one training pair per galaxy. Every step therefore
sees all 30 targets of each of its galaxies with no label noise. This route has not yet been scored: its
earlier run failed on an endpoint (SSH) error, and the six-sample version ran out of scoring time. This version
makes a single greedy call (300 calls in all). The instruction is cut to one sentence, since training teaches
the format, and images are taken at 320 px, so each step is cheaper.

A short parser of its own reads the lines. Each reply's values are turned into fractions, normalised per
question and clipped. A '-' or an unreadable line stays without a value. Nothing is fitted."""

import re

import dspy

from search import program_api as api

IDEA = "Retry of single greedy ten-line percentage regression (never scored: SSH failure) with a short prompt and 320 px for more steps; all 30 exact targets per step."

CONFIG = {'image_size': 320, 'lora_rank': 32, 'lora_layers': 'all', 'train_vision': False, 'batch_size': 8,
          'lr': 0.0002, 'warmup_steps': 30, 'augment': 'flip_rot90', 'grad_checkpoint': False}

INSTRUCTIONS = ("Galaxy Zoo image. For each of the ten questions write one line '<question>: N N ...' with the "
                "percentage of volunteers choosing each answer, '-' where nobody was asked.")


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
        reply = api.ask(self.full, image)
        return api.result(api.clip(api.normalise(parse_reply(reply))))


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
