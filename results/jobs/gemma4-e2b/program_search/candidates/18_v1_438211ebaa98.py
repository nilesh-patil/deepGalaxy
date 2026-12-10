"""Three greedy requests per galaxy with different framings (direct estimate, imagined crowd, reminder of how often
votes split). Each reply is a compact block of ten numbered lines such as "1: 20 75 5": the question number, then
the percentages of its answers in the listed order, with no answer names. Decoding time dominates the cost of a
call, so this reply is about half as long as the ten-line named format, and three framings cost about what two did.

A small parser reads each numbered line (the first k numbers for a question of k answers; a line it cannot read
leaves its question without values) and turns percentages into fractions. Each reading is divided per question
by its sum, the readings are averaged place by place, divided by their sum again and clipped. A scoring-clock
guard (active only while scoring) drops the later framings rather than run past the time limit. The optimisation
step runs dspy.GEPA in timed rounds over the three instructions, handing over after each round."""

import math
import random
import re
import threading
import time

import dspy

from search import program_api as api

IDEA = "Compact numbered-line replies (no answer names, half the tokens) buy three framings per galaxy; own parser, plain mean, GEPA rounds, clock guard."

MAX_REPLY = 170
N_DEV = 20
N_TRAIN = 300
RESERVE = 40
ROUND_SECONDS = 450

SCORING_BUDGET = 1070.0
EXPECTED_GALAXIES = 300
IN_FLIGHT = 16
IDLE_RESET = 90.0

DESCRIBE = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it have features "
                          "or a disk, or is the image a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge, compared with the rest of the galaxy?",
    "how-rounded": "How rounded is it?",
    "bulge-shape": "Does the galaxy have a bulge at its centre? If so, what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "something-odd": "Is there anything odd about the galaxy?",
}

LINE = re.compile(r"^\W*(?:q(?:uestion)?\s*)?(\d{1,2})\s*[:.)]\s*(.*)$", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:\.\d+)?")
LETTER = re.compile(r"[A-Za-z]")


def tail():
    rows, form = [], []
    for i, q in enumerate(api.QUESTIONS, 1):
        answers = api.QUESTIONS[q]
        rows.append(f"{i}. {DESCRIBE.get(q, q)} Answers, in this order: {', '.join(answers)}.")
        form.append(f"{i}: " + " ".join("N" for _ in answers))
    return ("The questions:\n" + "\n".join(rows) + "\nReply with exactly ten lines and nothing else. Each line is "
            "the question number, a colon, then the percentage of volunteers choosing each of that question's "
            "answers in the order listed, separated by single spaces, each N a whole number from 0 to 100, the "
            "numbers on a line adding up to 100. Write no words and no answer names, only:\n" + "\n".join(form))


DIRECT = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to ten "
          "questions about it. For every question, estimate what percentage of the volunteers who were asked it "
          "chose each answer for this particular galaxy, judging from the image. Volunteers seldom all agree: "
          "unless the image is very clear, give the less likely answers a real share too. ")

CROWD = ("This is an image of a galaxy from the Sloan Digital Sky Survey, exactly as it was shown on the Galaxy Zoo "
         "website. Picture a crowd of volunteers, most of them not astronomers, each looking at this small image "
         "for a few seconds and clicking an answer to each question they are asked. Think about how unsure such a "
         "crowd would be about this particular image and which details only some of them would notice, and write "
         "how their clicks split, as percentages, for every question. ")

DOUBT = ("This is an image of a galaxy from the Sloan Digital Sky Survey, shown to Galaxy Zoo volunteers. Their votes "
         "on each question were usually split: even for a clear image a sizeable minority often picks another "
         "answer, and for a small, faint or blurry image the votes spread out widely over the answers. Look at how "
         "clear this particular image is and estimate how the votes split, as percentages, for every question. ")


def parse_compact(text):
    """Numbered lines -> 30 values (fractions); a question whose line is missing or short stays without values."""
    order = list(api.QUESTIONS)
    found, unnumbered = {}, []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = LINE.match(line)
        if m is None:
            nums = NUMBER.findall(line)
            if nums and LETTER.search(line) is None:
                unnumbered.append(nums)
            continue
        idx = int(m.group(1)) - 1
        if not 0 <= idx < len(order):
            continue
        q = order[idx]
        if q in found:
            continue
        nums = NUMBER.findall(m.group(2))
        k = len(api.QUESTIONS[q])
        if len(nums) >= k:
            found[q] = [float(x) / 100.0 for x in nums[:k]]
    if not found and unnumbered:
        for q, nums in zip(order, unnumbered):
            k = len(api.QUESTIONS[q])
            if len(nums) >= k:
                found[q] = [float(x) / 100.0 for x in nums[:k]]
    return api.values(found)


def scoring():
    try:
        left = api.time_left()
    except Exception:
        return True
    try:
        return math.isinf(float(left))
    except Exception:
        return True


class Clock:
    """Seconds per model call while scoring, to decide whether a further framing still fits the time limit."""

    def __init__(self):
        self.lock = threading.Lock()
        self.start = 0.0
        self.last = -1.0e9
        self.started = 0
        self.done = 0
        self.mode = None

    def begin(self):
        now = time.time()
        mode = scoring()
        with self.lock:
            if mode != self.mode or now - self.last > IDLE_RESET:
                self.start, self.started, self.done, self.mode = now, 0, 0, mode
            self.started += 1
            self.last = now

    def finished(self, calls):
        with self.lock:
            self.done += calls
            self.last = time.time()

    def room(self, calls, per_rest):
        if not scoring():
            return True
        with self.lock:
            if self.done < IN_FLIGHT:
                return True
            elapsed = time.time() - self.start
            rate = elapsed / self.done
            rest = max(EXPECTED_GALAXIES - self.started, 0) * per_rest + IN_FLIGHT + calls
            return elapsed + rate * rest < SCORING_BUDGET


CLOCK = Clock()


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.direct = dspy.Predict(api.GalaxyVotes.with_instructions(DIRECT + tail()), max_tokens=MAX_REPLY)
        self.crowd = dspy.Predict(api.GalaxyVotes.with_instructions(CROWD + tail()), max_tokens=MAX_REPLY)
        self.doubt = dspy.Predict(api.GalaxyVotes.with_instructions(DOUBT + tail()), max_tokens=MAX_REPLY)

    def forward(self, image):
        CLOCK.begin()
        readings = []
        for i, predictor in enumerate((self.direct, self.crowd, self.doubt)):
            if i > 0 and not CLOCK.room(1, i + 1):
                break
            try:
                reply = api.ask(predictor, image)
            except Exception:
                reply = None
            CLOCK.finished(1)
            if reply is not None:
                readings.append(api.normalise(parse_compact(reply)))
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
