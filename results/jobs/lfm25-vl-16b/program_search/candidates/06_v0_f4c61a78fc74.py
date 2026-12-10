"""One request per question, for all ten questions (so no scored place is left empty by the tree walk). Each
request describes the question, its answers and which volunteers were asked it, and asks for one line of
percentages. Three sampled replies of each request (seeds set by the harness) are each read with the standard
per-question parser, and their plain mean is taken. Each question's values are divided by their sum and clipped.
There is no optimisation step."""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Ten per-question calls (all questions), three sampled replies of written percentages at temperature 1.0 averaged, normalised per question; no optimiser."

N_SAMPLES = 3
TEMPERATURE = 1.0

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features "
                          "or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the galaxy (a ring, lens, dust lane, irregular shape, "
                     "merger or disturbance)?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "bulge-shape": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def context_of(question):
    parents = [(q, a) for (q, a), follow in api.FOLLOW_UP.items() if question in follow]
    if not parents:
        return "Every volunteer was asked this question."
    said = " or ".join(f"'{a}' to '{q}'" for q, a in parents)
    return f"Only volunteers who had answered {said} were asked it; give the shares among them."


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{HINTS.get(question, question)} The answers were: {answers}. {context_of(question)}\n"
            "Look closely at this particular image and estimate what percentage of volunteers chose each answer. "
            "Volunteers often disagree, so do not put everything on one answer unless the image is very clear. "
            "Answer with exactly one line in this format, each N a whole number from 0 to 100, the numbers adding "
            "up to 100:\n" + api.FORMAT_LINES[question])


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def one(self, lm, question, image):
        if lm is None:
            replies = api.ask_samples(self.ask[question], image, n=N_SAMPLES, temperature=TEMPERATURE)
        else:
            with dspy.context(lm=lm):
                replies = api.ask_samples(self.ask[question], image, n=N_SAMPLES, temperature=TEMPERATURE)
        k = len(api.QUESTIONS[question])
        read = [api.parse_question(r, question) for r in (replies or []) if isinstance(r, str)]
        if not read:
            return [api.NO_VALUE] * k
        return api.mean(read)

    def forward(self, image):
        lm = dspy.settings.lm
        questions = list(api.QUESTIONS)
        with ThreadPoolExecutor(max_workers=len(questions)) as ex:
            found = dict(zip(questions, ex.map(lambda q: self.one(lm, q, image), questions)))
        return api.result(api.clip(api.normalise(api.values(found))))
