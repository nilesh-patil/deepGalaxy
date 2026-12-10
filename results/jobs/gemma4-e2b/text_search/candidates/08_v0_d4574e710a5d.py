"""One greedy call per galaxy asking for the standard ten-line named reply ("smooth-or-featured: smooth=N ..."),
read with api.parse, divided per question by its sum and clipped. Only the direct framing of the given program is
kept, so there is one call (half the training sequences, half the scoring time), and there is no optimisation
step. The config tests a different direction from the other candidates: the vision tower is adapted too (rank 8,
lr 1e-4), with images resized to 512 px. Batch 1, grad_accum 8 and gradient checkpointing keep it inside
memory."""

import dspy

from search import program_api as api

IDEA = "Single named ten-line call; adapter also on the vision tower (rank 8) at 512 px, batch 1 with checkpointing."

MAX_REPLY = 300

DESCRIBE = {
    "smooth-or-featured": "simply smooth and rounded, features or a disk, or a star/artifact?",
    "disk-edge-on": "could this be a disk viewed edge-on?",
    "has-spiral-arms": "any sign of a spiral arm pattern?",
    "bar": "any sign of a bar through the centre?",
    "bulge-size": "how prominent is the central bulge?",
    "how-rounded": "how rounded is it?",
    "bulge-shape": "is there a central bulge, and what shape?",
    "spiral-winding": "how tightly wound are the arms?",
    "spiral-arm-count": "how many spiral arms?",
    "something-odd": "anything odd?",
}


def instruction_text():
    meaning = "\n".join(f"- {q}: {DESCRIBE.get(q, q)}" for q in api.QUESTIONS)
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("Galaxy Zoo image of an SDSS galaxy. For every question, estimate the percentage of the volunteers "
            "asked it who chose each answer.\n" + meaning
            + "\nReply with exactly these ten lines, each N a whole number, each line summing to 100:\n" + lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.direct = dspy.Predict(api.GalaxyVotes.with_instructions(instruction_text()), max_tokens=MAX_REPLY)

    def forward(self, image):
        try:
            reply = api.ask(self.direct, image)
        except Exception:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.parse(reply or ""))))


CONFIG = {'image_size': 512, 'lora_rank': 8, 'lora_layers': 'all', 'train_vision': True, 'lr': 0.0001,
          'batch_size': 1, 'grad_accum': 8, 'grad_checkpoint': True, 'augment': 'flip_rot90', 'warmup_steps': 20,
          'weight_decay': 0.0}


def shares(question, fractions):
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """The only request asks for the ten-line reply, so the target is always the ten lines
    "<question>: <answer>=N ..." in the order of api.QUESTIONS, N the volunteers' percentage rounded to a whole
    number. A question nobody was asked for this galaxy (its fractions are None) gets equal shares (100 split
    evenly over its answers, each rounded)."""
    return "\n".join(q + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                         for a, v in zip(api.QUESTIONS[q], shares(q, fractions)))
                     for q in api.QUESTIONS)
