"""Two greedy requests per galaxy with different framings: one asks directly for the percentages, the other asks
the model to picture the crowd of mostly non-expert volunteers glancing at the image and how their clicks split.
Each reply (ten lines, capped at 300 tokens) is read with api.parse and divided per question by its sum; the two
are averaged place by place (api.mean), divided by their sum again and clipped. The optimisation step hands over
the zero-shot program, then runs dspy.GEPA in timed rounds over both instructions, handing over after each round."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Plain mean of two differently framed ten-line calls (direct estimate, imagined crowd of glancing volunteers), both instructions refined by GEPA rounds."

MAX_REPLY = 300
N_DEV = 20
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


def tail():
    meaning = "\n".join(f"- {q}: {DESCRIBE.get(q, q)}" for q in api.QUESTIONS)
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return ("The questions:\n" + meaning + "\nReply with exactly these ten lines and nothing else, each N a whole "
            "number from 0 to 100, the numbers on each line adding up to 100:\n" + lines)


DIRECT = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered up to ten "
          "questions about it. For every question, estimate what percentage of the volunteers who were asked it "
          "chose each answer for this particular galaxy, judging from the image. Volunteers seldom all agree: "
          "unless the image is very clear, give the less likely answers a real share too. ")

CROWD = ("This is an image of a galaxy from the Sloan Digital Sky Survey, exactly as it was shown on the Galaxy Zoo "
         "website. Picture a crowd of volunteers, most of them not astronomers, each looking at this small image "
         "for a few seconds and clicking an answer to each question they are asked. Think about how unsure such a "
         "crowd would be about this particular image, how faint or small it looks and which details only some of "
         "them would notice, and write how their clicks split, as percentages, for every question. ")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.direct = dspy.Predict(api.GalaxyVotes.with_instructions(DIRECT + tail()), max_tokens=MAX_REPLY)
        self.crowd = dspy.Predict(api.GalaxyVotes.with_instructions(CROWD + tail()), max_tokens=MAX_REPLY)

    def forward(self, image):
        readings = []
        for predictor in (self.direct, self.crowd):
            try:
                reply = api.ask(predictor, image)
            except Exception:
                continue
            readings.append(api.normalise(api.parse(reply or "")))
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


# --- added for variant B (by hand, before the search; nothing above this line changed) ---------------------------
import random as _b_random
import re as _b_re

# The config of the text-route round the model's stage b adapter came from (the config of round 1 of the config search (stage b's round); fields of variant B only).
CONFIG = {'image_size': None, 'processor_kwargs': {}, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0002, 'batch_size': 2, 'grad_accum': 4, 'grad_checkpoint': False, 'augment': 'flip_rot90', 'warmup_steps': 20, 'weight_decay': 0.0, 'seed': 0}


def _b_shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def _b_line(question, fractions):
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], _b_shares(question, fractions)))


def _b_ten_lines(fractions):
    return "\n".join(_b_line(q, fractions) for q in api.QUESTIONS)


def target_reply(request_text, fractions):
    """Every request of this program asks for the ten-line reply, so the target is always the ten lines
    "<question>: <answer>=N ..." in the order of the questions, N the volunteers' percentage rounded to a whole
    number. A question nobody was asked for this galaxy (its fractions are None) gets equal shares (100 split
    evenly, rounded)."""
    return _b_ten_lines(fractions)
