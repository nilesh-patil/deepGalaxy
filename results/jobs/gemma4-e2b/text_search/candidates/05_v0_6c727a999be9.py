"""One greedy call per galaxy. The reply is ten short lines, one per question in the order of api.QUESTIONS, each
'qN' followed by that question's percentages as bare whole numbers in the order of its answers ("q1 62 35 3").
That is about half the tokens of the named format. The instruction is kept short so the training sequences are
short. A small parser reads each line (percentages -> fractions; a line with too few numbers is left without
values). Each question is divided by its sum and clipped. All four earlier candidates ran out of GPU memory, so
training uses gradient checkpointing, batch 2 and grad_accum 4, with the vision tower frozen."""

import re

import dspy

from search import program_api as api

IDEA = "Single compact ten-line call of bare percentages, short prompt; memory-safe config (grad checkpointing, batch 2, frozen vision)."

MAX_REPLY = 120
ORDER = tuple(api.QUESTIONS)

DESCRIBE = {
    "smooth-or-featured": "smooth, featured or disk, or star/artifact",
    "disk-edge-on": "disk seen edge-on",
    "has-spiral-arms": "spiral arms",
    "bar": "bar through the centre",
    "bulge-size": "size of the central bulge",
    "how-rounded": "how rounded",
    "bulge-shape": "shape of the bulge",
    "spiral-winding": "how tightly wound the arms are",
    "spiral-arm-count": "number of spiral arms",
    "something-odd": "anything odd",
}


def instruction_text():
    rows = [f"q{i + 1} {DESCRIBE.get(q, q)}: " + ", ".join(api.QUESTIONS[q]) for i, q in enumerate(ORDER)]
    return ("Galaxy Zoo image of an SDSS galaxy. For each question give the percentage of volunteers choosing each "
            "answer.\n" + "\n".join(rows)
            + "\nReply with ten lines 'qN' then whole-number percentages in the answer order, summing to 100, "
              "e.g. q1 62 35 3")


LINE = re.compile(r"q\s*(\d+)\s*[:.)=-]?\s*([^\n]*)", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def read_reply(text):
    found = {}
    for m in LINE.finditer(text or ""):
        i = int(m.group(1)) - 1
        if i < 0 or i >= len(ORDER) or ORDER[i] in found:
            continue
        q = ORDER[i]
        k = len(api.QUESTIONS[q])
        nums = NUMBER.findall(m.group(2))
        if len(nums) >= k:
            found[q] = [float(x) / 100.0 for x in nums[:k]]
    return api.values(found)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(instruction_text()), max_tokens=MAX_REPLY)

    def forward(self, image):
        try:
            reply = api.ask(self.predict, image)
        except Exception:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(read_reply(reply or ""))))


CONFIG = {'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0002, 'batch_size': 2,
          'grad_accum': 4, 'grad_checkpoint': True, 'augment': 'flip_rot90', 'warmup_steps': 20}


def shares(question, fractions):
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """The only request is the ten-line one, so the target is always ten lines 'q<i> N N ...' (i = 1..10 in the
    order of api.QUESTIONS), N the volunteers' percentage for each answer in api.QUESTIONS order, rounded to a whole
    number. A question nobody was asked for this galaxy (its fractions are None) gets equal shares: 100 split
    evenly over its answers, each rounded."""
    lines = []
    for i, q in enumerate(ORDER):
        lines.append(f"q{i + 1} " + " ".join(str(int(round(100 * v))) for v in shares(q, fractions)))
    return "\n".join(lines)
