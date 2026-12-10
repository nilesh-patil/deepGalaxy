"""One request per galaxy: a hand-written instruction asking for the ten-line format (read with api.parse, divided
per question by its sum, clipped), with labeled pool galaxies (their image and their vote fractions written out
in the ten-line format, the pool's own `answer` text) placed before the question as earlier turns. The point is
to show the model what real vote splits look like, since every program so far is off in its average levels. The
optimisation step hands over the zero-shot program, checks with one call that a request with an example image
is taken, then does a random search over draws of one to three pool galaxies, each draw scored with api.metric
on the same held-out pool galaxies, handing over every improvement."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single ten-line call with one to three labeled pool galaxies (image plus real vote split) as examples, chosen by random search on api.metric, to anchor the model's levels."

MAX_REPLY = 260
N_DEV = 40
DEMO_COUNTS = (1, 2, 3, 2)
RESERVE = 25

DESCRIBE = {
    "smooth-or-featured": "is the galaxy simply smooth and rounded with no sign of a disk, does it have features "
                          "or a disk, or is the image a star or artifact?",
    "disk-edge-on": "could this be a disk viewed edge-on?",
    "has-spiral-arms": "is there any sign of a spiral arm pattern?",
    "bar": "is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "how prominent is the central bulge, compared with the rest of the galaxy?",
    "how-rounded": "how rounded is it?",
    "bulge-shape": "does the galaxy have a bulge at its centre? If so, what shape?",
    "spiral-winding": "how tightly wound do the spiral arms appear?",
    "spiral-arm-count": "how many spiral arms are there?",
    "something-odd": "is there anything odd about the galaxy?",
}


def output_name():
    try:
        return next(iter(api.GalaxyVotes.output_fields))
    except Exception:
        return "answer"


OUT = output_name()


def instructions():
    meaning = "\n".join(f"- {q}: {DESCRIBE.get(q, q)}" for q in api.QUESTIONS)
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to ten "
            "questions about it:\n" + meaning + "\n"
            "For every question, estimate what percentage of the volunteers who were asked it chose each answer for "
            "this particular galaxy, judging from the image. Volunteers seldom all agree: unless the image is very "
            "clear, give the less likely answers a real share too. Write one line for each question the volunteers "
            "would have been asked about this galaxy (a question is asked only when an earlier answer leads to it; "
            "when unsure, write the line), each N a whole number from 0 to 100, the numbers on each line adding up "
            "to 100, in this format and nothing else:\n" + lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(instructions()), max_tokens=MAX_REPLY)

    def forward(self, image):
        try:
            reply = api.ask(self.predict, image)
        except Exception:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.parse(reply or ""))))


def with_demos(program, examples):
    candidate = program.deepcopy()
    candidate.predict.demos = [ex.copy(**{OUT: ex.answer}) for ex in examples]
    return candidate


def score_metric(gold, pred, trace=None):
    return float(api.metric(gold, pred))


def evaluate(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=score_metric, num_threads=16,
                              display_progress=False, max_errors=len(devset) + 1)
    result = evaluator(program)
    value = getattr(result, "score", result)
    if isinstance(value, (tuple, list)):
        value = value[0]
    return float(value)


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(N_DEV, max(4, len(pool) // 2))
    devset, rest = pool[:n_dev], pool[n_dev:]
    rest = [ex for ex in rest if ex.answer]
    if len(rest) < 3:
        return program

    # One call with an example image first: if such a request is refused, keep the zero-shot program.
    try:
        api.ask(with_demos(program, rest[:1]).predict, devset[0].image)
    except Exception:
        return program

    start = time.time()
    try:
        best_score = evaluate(program, devset)
    except Exception:
        return program
    last_eval = time.time() - start
    best = program

    draw = 0
    while api.time_left() > 1.6 * last_eval + RESERVE:
        draw += 1
        k = min(DEMO_COUNTS[draw % len(DEMO_COUNTS)], len(rest))
        examples = random.Random(draw).sample(rest, k)
        candidate = with_demos(program, examples)
        start = time.time()
        try:
            score = evaluate(candidate, devset)
        except Exception:
            continue
        last_eval = max(last_eval, time.time() - start)
        if score > best_score:
            best, best_score = candidate, score
            api.handover(best)
    return best
