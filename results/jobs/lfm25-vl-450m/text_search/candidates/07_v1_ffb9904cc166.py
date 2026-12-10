"""One request per galaxy. The reply is ten short lines, one per question in the order of api.QUESTIONS, each line
only the whole-number percentages of that question's answers in the order listed, separated by spaces (for
example "80 15 5"). There are no question or answer names, so a reply is about 80 tokens instead of the about 180
of the standard format. That keeps a single greedy call per galaxy well inside the scoring limit. The earlier
ten-line candidate failed only because it drew four samples.

One request per galaxy means one training pair per galaxy. In 20 minutes the adapter sees many more distinct
galaxies than any per-question or per-answer program. The images are resized to 256 px, which makes each step
cheaper and allows more steps, and the vision tower is trained too.

Reading: the program's own parser takes the lines in order. A line with exactly k numbers gives the question's
percentages, turned into fractions. A line it cannot read leaves that question without a value. Values are then
divided per question by their sum and clipped.
"""

import math

import dspy

from search import program_api as api

IDEA = "Single greedy call per galaxy with a compact numbers-only ten-line reply (~80 tokens), 256px images, vision tower trained: most galaxies seen in training, fast scoring."

CONFIG = {'image_size': 256, 'lora_rank': 32, 'lora_layers': 'all', 'train_vision': True, 'lr': 0.0003,
          'batch_size': 16, 'augment': 'flip_rot90', 'warmup_steps': 30}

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
    lines = [f"{i + 1}. {q} ({QUESTION_TEXT.get(q, q)}); answers in this order: {', '.join(api.QUESTIONS[q])}"
             for i, q in enumerate(api.QUESTIONS)]
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered these "
            "questions about it:\n" + "\n".join(lines) + "\nFor each question estimate what percentage of "
            "volunteers chose each answer. Reply with exactly ten lines, one per question in the order above. "
            "Each line holds only the whole-number percentages of that question's answers, in the order given, "
            "separated by single spaces and adding up to 100 (for example: 80 15 5). Write nothing else.")


def has_digit(line):
    return any(c.isdigit() for c in line)


def numbers(line):
    """The numbers written in a line (digits, optionally followed by a dot and more digits), as strings."""
    found = []
    i, n = 0, len(line)
    while i < n:
        if line[i].isdigit():
            j = i
            while j < n and line[j].isdigit():
                j += 1
            if j + 1 < n and line[j] == "." and line[j + 1].isdigit():
                j += 1
                while j < n and line[j].isdigit():
                    j += 1
            found.append(line[i:j])
            i = j
        else:
            i += 1
    return found


def read_reply(text):
    """{question: [fractions]} for every line that holds exactly the question's number of values."""
    lines = [l for l in (text or "").strip().splitlines() if has_digit(l)]
    per_q = {}
    for q, line in zip(api.QUESTIONS, lines):
        if ":" in line:
            line = line.rsplit(":", 1)[1]
        nums = numbers(line)
        if len(nums) == len(api.QUESTIONS[q]):
            per_q[q] = [float(x) / 100.0 for x in nums]
    return per_q


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.votes = dspy.Predict(api.GalaxyVotes.with_instructions(instructions()))

    def forward(self, image):
        try:
            reply = api.ask(self.votes, image)
        except Exception:
            reply = ""
        return api.result(api.clip(api.normalise(api.values(read_reply(reply)))))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def percents(sh):
    """Shares as whole percentages summing to 100 (largest remainder, ties to the earlier answer)."""
    raw = [s * 100 for s in sh]
    base = [int(math.floor(r + 1e-9)) for r in raw]
    rest = 100 - sum(base)
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[:max(rest, 0)]:
        base[i] += 1
    return base


def target_reply(request_text, fractions):
    """The ten lines this program's single request asks for, one per question in the order of api.QUESTIONS.
    Each line holds only the whole-number percentages of that question's answers, in the order of
    api.QUESTIONS[question], separated by single spaces. The percentages are the vote fractions (clipped, divided
    by the question's sum), rounded by largest remainder so a line adds up to 100. A question nobody was asked for
    this galaxy (its fractions are None) gets equal shares written the same way: "50 50", "34 33 33",
    "25 25 25 25", "17 17 17 17 16 16". The request text is not needed: every request of this program asks for the
    same ten lines."""
    return "\n".join(" ".join(str(p) for p in percents(shares(q, fractions))) for q in api.QUESTIONS)
