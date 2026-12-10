"""Two readings of the same galaxy, averaged place by place (the plain mean of calls).

First, the single call of the earlier DSPy prompt stage (the stored optimised prompt). It is told to skip any
thinking ("/no_think") and to reply with only the ten answer lines, and the call is capped at 240 new tokens.
This reading's per-answer means sit nearer the volunteers' means (constant-answer score 0.311 against 0.345 for
the letters).

Second, the ten lettered questions read from first-token probabilities, which carry more per-galaxy signal.

Each reading is divided by its sum per question. The two are averaged place by place over the readings that
have a value there, so a truncated or unreadable text line leaves the letter reading alone, then clipped. No
optimisation step: this measures whether two differently-wrong readouts of the same model cancel part of each
other's error."""

import string

import dspy

from search import program_api as api

IDEA = "Plain mean of two readings: the stored prompt's ten written percentage lines (told /no_think, bare lines, capped tokens) and the ten letter-probability readouts."

LETTERS = string.ascii_uppercase
TEXT_TOKENS = 240

PARENTS = {}
for parent_answer, follow_ups in api.FOLLOW_UP.items():
    for follow_up in follow_ups:
        PARENTS.setdefault(follow_up, []).append(parent_answer)

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk or features, does it show features or a disk, or is the image a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on (a thin line or flat ellipse seen from the side)?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar (a straight elongated feature) through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd (a ring, lens, disturbance, dust lane, irregular shape, merger, overlapping object)?",
    "how-rounded": "How rounded is the galaxy: completely round, in between, or cigar-shaped?",
    "bulge-shape": "Seen edge-on, does the galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def text_prompt():
    base = api.stored_prompt() or api.SEED_INSTRUCTIONS
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("/no_think\n" + base + "\n\nAnswer at once, without any reasoning or thinking. Reply with only these "
            "ten lines, in this order and format and nothing else, each N a whole number from 0 to 100:\n"
            + lines + "\n/no_think")


def letter_instructions(question):
    answers = api.QUESTIONS[question]
    lines = [
        "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers, members of the "
        "public looking at this same small image, were asked a question about it. Volunteers often disagree, "
        "especially for faint, small or ambiguous galaxies.",
        f"Question '{question}': " + HINTS.get(question, question.replace("-", " ") + "?"),
    ]
    if PARENTS.get(question):
        reached = " or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        lines.append(f"This question was only asked of volunteers who had answered {reached}; answer as one of "
                     "those volunteers would.")
    lines.append("The answers:")
    for letter, answer in zip(LETTERS, answers):
        lines.append(f"{letter}) {answer}")
    lines.append("Think of one volunteer picked at random. Reply with only the single capital letter of the "
                 "answer that volunteer gave, nothing else.")
    return "\n".join(lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.text = dspy.Predict(api.GalaxyVotes.with_instructions(text_prompt()), max_tokens=TEXT_TOKENS)
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(letter_instructions(q)))
                    for q in api.QUESTIONS}

    def forward(self, image):
        written = api.normalise(api.parse(api.ask(self.text, image)))
        found = {}
        for q, answers in api.QUESTIONS.items():
            letters = list(LETTERS[:len(answers)])
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=4)
            found[q] = [probs.get(letter) for letter in letters]
        lettered = api.normalise(api.values(found))
        return api.result(api.clip(api.mean([written, lettered])))
