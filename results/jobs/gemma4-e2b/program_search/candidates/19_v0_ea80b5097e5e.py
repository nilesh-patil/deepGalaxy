"""One greedy request per galaxy: the hand-written direct instruction of the best program so far (not the stored
stage-d prompt, which collapsed to a constant), with labelled pool galaxies placed before it as examples. Each
example is the galaxy's image and its real vote percentages in the ten-line format. Real votes are split, so the
examples show the model how spread-out the crowd's answers are. The reply is read with api.parse, divided per
question by its sum and clipped.

The optimisation step first probes whether a request with several images is taken at all. If it is, a random
search over example sets runs: one mostly-smooth galaxy, one mostly-featured galaxy and sometimes one with many
questions answered, 1 to 3 examples in all. Each set is scored with api.metric on held-out pool galaxies against
the zero-shot program, and every improvement is handed over. If several images are refused, the examples are
left out and dspy.GEPA rewrites the instruction instead. A request that fails with examples falls back to the
same request without them."""

import random
import time

import dspy

from search import program_api as api

IDEA = "One ten-line call with 1-3 labelled pool galaxies (real split vote percentages) as examples, chosen by stratified random search on the pool; GEPA if multi-image is refused."

MAX_REPLY = 300
N_DEV = 32
N_TRAIN = 300
RESERVE = 40
ROUND_SECONDS = 450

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


def instructions():
    meaning = "\n".join(f"- {q}: {DESCRIBE.get(q, q)}" for q in api.QUESTIONS)
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to ten "
            "questions about it. For every question, estimate what percentage of the volunteers who were asked it "
            "chose each answer for this particular galaxy, judging from the image. Volunteers seldom all agree: "
            "unless the image is very clear, give the less likely answers a real share too. Earlier galaxies, if "
            "shown, come with the volunteers' real percentages; judge this galaxy on its own image.\n"
            "The questions:\n" + meaning + "\nReply with these lines and nothing else, each N a whole number from "
            "0 to 100, the numbers on each line adding up to 100:\n" + lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(instructions()), max_tokens=MAX_REPLY)
        self.plain = dspy.Predict(api.GalaxyVotes.with_instructions(instructions()), max_tokens=MAX_REPLY)

    def forward(self, image):
        try:
            reply = api.ask(self.predict, image)
        except Exception:
            if not self.predict.demos:
                return api.result([api.NO_VALUE] * api.N_VALUES)
            try:
                reply = api.ask(self.plain, image)
            except Exception:
                return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.parse(reply or ""))))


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


def gepa_rounds(program, devset, rest, per_galaxy):
    best, rnd = program, 0
    while True:
        span = min(api.time_left() - RESERVE, ROUND_SECONDS)
        if span < 60:
            break
        budget = int(span / (0.9 * per_galaxy + 1.0))
        if budget < 2 * len(devset) + 10:
            break
        rnd += 1
        trainset = list(rest)
        random.Random(rnd).shuffle(trainset)
        trainset = trainset[:N_TRAIN]
        try:
            gepa = dspy.GEPA(metric=api.metric, reflection_lm=api.proposer_lm(), max_metric_calls=budget,
                             reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=rnd)
            best = gepa.compile(best, trainset=trainset, valset=devset)
        except Exception:
            break
        api.handover(best)
    return best


def as_demo(example, field):
    if field == "answer":
        return example
    return example.copy(**{field: example.answer})


def leading_share(example, index):
    try:
        share = example.fractions[api.question_slice(api.FIRST_QUESTION)][index]
    except Exception:
        return 0.0
    return share if share is not None else 0.0


def draw(rng, smooth, featured, rich):
    picks = [rng.choice(smooth), rng.choice(featured)]
    k = rng.choice((1, 2, 3))
    if k == 3:
        extra = rng.choice(rich)
        if all(extra.galaxy_id != p.galaxy_id for p in picks):
            picks.append(extra)
    if k == 1:
        picks = [rng.choice(picks)]
    rng.shuffle(picks)
    return picks


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(N_DEV, max(4, len(pool) // 3))
    devset, rest = pool[:n_dev], pool[n_dev:]
    if len(rest) < 4:
        return program

    start = time.time()
    try:
        base_score = evaluate(program, devset)
    except Exception:
        return program
    one_eval = time.time() - start
    per_galaxy = max(one_eval / n_dev, 0.05)

    try:
        field = next(iter(api.GalaxyVotes.output_fields))
    except Exception:
        field = "answer"
    labelled = [as_demo(ex, field) for ex in rest if getattr(ex, "answer", None)]
    if len(labelled) < 3:
        return gepa_rounds(program, devset, rest, per_galaxy)

    # Does the model's processor take a request with several images?
    accepted = False
    try:
        probe = program.deepcopy()
        probe.predict.demos = [labelled[0]]
        reply = api.ask(probe.predict, devset[0].image)
        accepted = bool(reply) and any(v is not None for v in api.parse(reply))
    except Exception:
        accepted = False
    if not accepted:
        return gepa_rounds(program, devset, rest, per_galaxy)

    smooth = [ex for ex in labelled if leading_share(ex, 0) >= 0.5] or labelled
    featured = [ex for ex in labelled if leading_share(ex, 1) >= 0.5] or labelled
    rich = [ex for ex in labelled if ex.answer.count("\n") >= 4] or labelled

    best, best_score = program, base_score
    rng = random.Random(1)
    while api.time_left() > 1.6 * one_eval + RESERVE:
        candidate = program.deepcopy()
        candidate.predict.demos = draw(rng, smooth, featured, rich)
        try:
            score = evaluate(candidate, devset)
        except Exception:
            continue
        if score > best_score:
            best, best_score = candidate, score
            api.handover(best)
    return best
