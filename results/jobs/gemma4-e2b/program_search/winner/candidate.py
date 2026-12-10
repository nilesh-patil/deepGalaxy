"""Two greedy requests per galaxy with different framings (a direct estimate; a crowd of mostly non-expert
volunteers glancing at the image). Both reply in a compact numbered format ("1 smooth=N featured-or-disk=N
artifact=N", ...), which costs fewer new tokens than the named ten-line format, so two calls per galaxy fit the
scoring clock with a margin. The question meanings and the reply format are handed in as a fixed input field, so
the instruction text GEPA rewrites is only the framing and the format cannot be lost. Replies are read line by
line by number with api.parse_question (falling back to api.parse for a question whose numbered line is missing),
each reading divided per question by its sum, the two averaged place by place, divided by the sum again and
clipped. The optimisation step hands over the zero-shot program, then runs dspy.GEPA in timed rounds."""

import random
import re
import time

import dspy

from search import program_api as api

IDEA = "Two framings (direct, glancing crowd) averaged, compact numbered reply format fixed in an input field with a numbered-line parser for speed; GEPA rewrites only the framings."

MAX_REPLY = 180
N_DEV = 20
N_TRAIN = 300
RESERVE = 40
ROUND_SECONDS = 450

QLIST = list(api.QUESTIONS)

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

LINE = re.compile(r"^\s*[Qq]?\s*(\d{1,2})\s*[.):\-]?\s+(.*\S)\s*$")


def reply_format():
    meaning = "\n".join(f"{i + 1} = {q}: {DESCRIBE.get(q, q)} (answers: {', '.join(api.QUESTIONS[q])})"
                        for i, q in enumerate(QLIST))
    lines = "\n".join(f"{i + 1} " + " ".join(f"{a}=N" for a in api.QUESTIONS[q]) for i, q in enumerate(QLIST))
    return ("The ten questions, by number:\n" + meaning + "\nReply with exactly these ten numbered lines and nothing "
            "else, each N a whole number from 0 to 100, the numbers on each line adding up to 100:\n" + lines)


FORMAT = reply_format()

DIRECT = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to ten "
          "questions about it. For every question, estimate what percentage of the volunteers who were asked it "
          "chose each answer for this particular galaxy, judging from the image. Volunteers seldom all agree: "
          "unless the image is very clear, give the less likely answers a real share too. Answer every line.")

CROWD = ("This is an image of a galaxy from the Sloan Digital Sky Survey, exactly as it was shown on the Galaxy Zoo "
         "website. Picture a crowd of volunteers, most of them not astronomers, each looking at this small image "
         "for a few seconds and clicking an answer to each question they are asked. Think about how unsure such a "
         "crowd would be about this particular image, how faint or small it looks and which details only some of "
         "them would notice, and write how their clicks split, as percentages, for every question. Answer every "
         "line.")


def signature(text):
    return api.GalaxyVotes.with_instructions(text).append(
        "questions", dspy.InputField(desc="the questions and the reply format"), type_=str)


def read_reply(text):
    text = (text or "").replace("*", "").replace("%", "")
    numbered = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        i = int(m.group(1)) - 1
        if 0 <= i < len(QLIST) and QLIST[i] not in numbered:
            numbered[QLIST[i]] = m.group(2)
    standard = api.parse(text)
    found = {}
    for q in QLIST:
        vals = api.parse_question(numbered[q], q) if q in numbered else None
        if vals is None or all(v is None for v in vals):
            vals = standard[api.question_slice(q)]
        found[q] = list(vals)
    return api.normalise(api.values(found))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.direct = dspy.Predict(signature(DIRECT), max_tokens=MAX_REPLY)
        self.crowd = dspy.Predict(signature(CROWD), max_tokens=MAX_REPLY)

    def forward(self, image):
        readings = []
        for predictor in (self.direct, self.crowd):
            try:
                reply = api.ask(predictor, image, questions=FORMAT)
            except Exception:
                continue
            readings.append(read_reply(reply))
        if not readings:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.normalise(api.mean(readings))))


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
    if len(rest) < 3:
        return program

    start = time.time()
    try:
        evaluate(program, devset)
    except Exception:
        return program
    per_galaxy = max((time.time() - start) / n_dev, 0.05)

    best, rnd = program, 0
    while True:
        span = min(api.time_left() - RESERVE, ROUND_SECONDS)
        if span < 60:
            break
        budget = int(span / (0.9 * per_galaxy + 1.0))
        if budget < 2 * n_dev + 10:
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
