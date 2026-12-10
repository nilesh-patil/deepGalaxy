"""Per-question lettered multiple choice, all ten questions asked, vote fractions read from the model's
first-token probabilities over the answer letters and divided by their sum. Each question's predictor gets one
example before the question: a pool galaxy image with an assistant answer giving the letter of the answer most of
its volunteers chose and its vote fractions written out ("B (volunteers: yes 20%, no 80%)"). So the model sees
how volunteers really split on a galaxy of the pool.

Each predictor's example is set by dspy.LabeledFewShot. Which pool galaxy each question gets is chosen by a
search scored with api.metric on a pool hold-out: a random draw first, then three questions' examples redrawn at
a time, keeping a draw only if it beats the best so far. A draw is only handed over when its hold-out run is not
much slower than the example-free program timed shortly before, since every example adds an image to each
request."""

import random
import string
import time

import dspy

from search import program_api as api

IDEA = "Letter-probability readout (all ten) plus one pool galaxy per question as an image example (plurality letter + its vote fractions), chosen by LabeledFewShot in a mutate-and-keep search on a pool hold-out."

LETTERS = string.ascii_uppercase
IN_FIELD = next(iter(api.GalaxyVotes.input_fields))
OUT_FIELD = next(iter(api.GalaxyVotes.output_fields))
THREADS = 16
SPEED_RATIO = 1.35   # a draw may be at most this much slower than the example-free program on the hold-out
MIN_VOTES = 10       # prefer example galaxies whose question had at least this many volunteers
REDRAWN = 3          # questions whose example is redrawn per search step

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


def instructions(question):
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
    lines.append("Think of one volunteer picked at random. Reply with the capital letter of the answer that "
                 "volunteer gave first.")
    return "\n".join(lines)


class Holder(dspy.Module):
    """One question's predictor on its own, so LabeledFewShot gives it its own example."""

    def __init__(self, predictor):
        super().__init__()
        self.predict = predictor

    def forward(self, **inputs):
        return self.predict(**inputs)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q, answers in api.QUESTIONS.items():
            letters = list(LETTERS[:len(answers)])
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=4)
            found[q] = [probs.get(letter) for letter in letters]
        return api.result(api.clip(api.normalise(api.values(found))))


def has_target(example, question):
    vals = example.fractions[api.question_slice(question)]
    return all(v is not None for v in vals)


def votes_of(example, question):
    try:
        return int((example.votes or {}).get(question) or 0)
    except Exception:
        return 0


def as_demo(example, question):
    """A pool galaxy as an example for one question: its plurality letter and its vote fractions written out."""
    answers = api.QUESTIONS[question]
    vals = example.fractions[api.question_slice(question)]
    top = max(range(len(answers)), key=lambda i: vals[i])
    split = ", ".join(f"{a} {round(100 * v)}%" for a, v in zip(answers, vals))
    extra = {OUT_FIELD: f"{LETTERS[top]} (volunteers: {split})"}
    if IN_FIELD != "image":
        extra[IN_FIELD] = example.image
    return example.copy(**extra)


def build(program, choice):
    candidate = program.deepcopy()
    for q, example in choice.items():
        holder = dspy.LabeledFewShot(k=1).compile(Holder(candidate.ask[q]), trainset=[as_demo(example, q)])
        candidate.ask[q] = holder.predict
    return candidate


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(0).shuffle(pool)
    n_val = min(40, max(4, len(pool) // 3))
    valset, trainset = pool[:n_val], pool[n_val:]
    usable = {}
    for q in api.QUESTIONS:
        reached = [ex for ex in trainset if has_target(ex, q)]
        many = [ex for ex in reached if votes_of(ex, q) >= MIN_VOTES]
        if many or reached:
            usable[q] = many or reached
    if not usable:
        return program
    evaluate = dspy.Evaluate(devset=valset, metric=api.metric, num_threads=THREADS, display_progress=False)

    def run(candidate):
        start = time.time()
        res = evaluate(candidate)
        return float(getattr(res, "score", res)), time.time() - start

    best, best_score = program, None
    base_score, base_took = run(program)
    best_score = base_score
    last_took = base_took
    current = None
    rng = random.Random(1)
    step = 0
    while api.time_left() > 2 * last_took + 30:
        step += 1
        if step % 6 == 0:  # re-time the example-free program, the endpoint's load changes
            _, base_took = run(program)
            if api.time_left() <= 2 * last_took + 30:
                break
        if current is None:
            choice = {q: rng.choice(exs) for q, exs in usable.items()}
        else:
            choice = dict(current)
            for q in rng.sample(sorted(choice), min(REDRAWN, len(choice))):
                choice[q] = rng.choice(usable[q])
        candidate = build(program, choice)
        score, took = run(candidate)
        last_took = max(took, base_took)
        if score > best_score and took <= SPEED_RATIO * base_took:
            best, best_score, current = candidate, score, choice
            api.handover(best)
    return best
