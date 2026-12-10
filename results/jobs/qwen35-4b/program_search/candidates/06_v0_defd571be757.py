"""One call per question, each answer labelled with a letter, the vote fractions read from the model's
probabilities for the first written letter (expected value over answer tokens). Every question is asked twice,
once with the answers in their order and once reversed, and the two readouts (each divided by its sum) are
averaged place by place, so a preference for the letter 'A' or for the first-listed answer cancels out. The tree
is walked: a follow-up question is asked when its parent answer is at least as likely as an even split of its
question (or unread). No optimisation step."""

import string

import dspy

from search import program_api as api

IDEA = "Per-question lettered choice read from first-token probabilities, asked in both answer orders and averaged to cancel position bias; tree walked to answers at least as likely as an even split."

LETTERS = string.ascii_uppercase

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


def instructions(question, answers):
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


def predictor(question, answers):
    return dspy.Predict(api.GalaxyVotes.with_instructions(instructions(question, answers)))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask_a = {q: predictor(q, tuple(a)) for q, a in api.QUESTIONS.items()}
        self.ask_b = {q: predictor(q, tuple(reversed(a))) for q, a in api.QUESTIONS.items()}

    def read(self, pred, image, question, answers):
        letters = list(LETTERS[:len(answers)])
        probs = api.ask_probabilities(pred, image, letters, max_tokens=4)
        by_answer = {a: probs.get(letter) for a, letter in zip(answers, letters)}
        vals = api.values({question: [by_answer[a] for a in api.QUESTIONS[question]]})
        return api.normalise(vals)

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            answers = tuple(api.QUESTIONS[q])
            first = self.read(self.ask_a[q], image, q, answers)
            second = self.read(self.ask_b[q], image, q, tuple(reversed(answers)))
            mine = api.mean([first, second])[api.question_slice(q)]
            found[q] = mine
            k = len(answers)
            for answer, v in zip(answers, mine):
                if v is None or v >= 1 / k:
                    todo += [f for f in api.FOLLOW_UP[(q, answer)] if f not in asked]
        return api.result(api.clip(api.values(found)))
