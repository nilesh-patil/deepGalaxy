"""One request per galaxy (the crowd framing: hurried, mostly non-expert volunteers), sent as two sampled replies
at temperature 0.8 with the harness's seeds, each in a compact numbered format ("1 smooth=N featured-or-disk=N
artifact=N", ...) capped at 180 new tokens. Each reply is read by number with api.parse_question (api.parse as
fallback) and divided per question by its sum; the two are averaged place by place, divided by the sum again and
clipped. The question meanings and reply format are a fixed input field. The optimisation step hands over the
zero-shot program, then searches the instruction with zero-shot dspy.MIPROv2 (no demos, proposer as prompt
model, minibatch trials sized from a timed evaluation); if MIPROv2 cannot run, dspy.COPRO is used instead."""

import random
import re
import time

import dspy

from search import program_api as api

IDEA = "Two sampled replies (seeds 0, 1; T=0.8) of a crowd-framed compact-format request averaged; the instruction chosen by zero-shot MIPROv2 (COPRO fallback)."

MAX_REPLY = 180
N_SAMPLES = 2
TEMPERATURE = 0.8
N_DEV = 24
N_TRAIN = 200
N_CANDIDATES = 6
MINIBATCH = 12
FULL_EVAL_STEPS = 5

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

CROWD = ("This is an image of a galaxy from the Sloan Digital Sky Survey, exactly as it was shown on the Galaxy Zoo "
         "website. Picture a crowd of volunteers, most of them not astronomers, each looking at this small image "
         "for a few seconds and clicking an answer to each question they are asked. Think about how unsure such a "
         "crowd would be about this particular image, how faint or small it looks and which details only some of "
         "them would notice, and write how their clicks split, as percentages, for every question. Answer every "
         "line.")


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
        signature = api.GalaxyVotes.with_instructions(CROWD).append(
            "questions", dspy.InputField(desc="the questions and the reply format"), type_=str)
        self.predict = dspy.Predict(signature, max_tokens=MAX_REPLY)

    def forward(self, image):
        try:
            replies = api.ask_samples(self.predict, image, N_SAMPLES, temperature=TEMPERATURE, questions=FORMAT)
        except Exception:
            replies = []
        readings = [read_reply(r) for r in replies if r]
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


def run_mipro(program, trainset, devset, n_trials, minibatch):
    tele = dspy.MIPROv2(metric=score_metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                        num_candidates=N_CANDIDATES, num_threads=16, max_bootstrapped_demos=0,
                        max_labeled_demos=0, init_temperature=1.0, verbose=False, seed=0)
    kwargs = dict(trainset=trainset, valset=devset, num_trials=n_trials, minibatch=True,
                  minibatch_size=minibatch, minibatch_full_eval_steps=FULL_EVAL_STEPS,
                  program_aware_proposer=False, data_aware_proposer=False, tip_aware_proposer=True,
                  fewshot_aware_proposer=False)
    try:
        return tele.compile(program, requires_permission_to_run=False, **kwargs)
    except TypeError:
        return tele.compile(program, **kwargs)


def run_copro(program, devset):
    tele = dspy.COPRO(prompt_model=api.proposer_lm(), metric=score_metric, breadth=4, depth=2,
                      init_temperature=1.0)
    return tele.compile(program, trainset=devset[:12],
                        eval_kwargs=dict(num_threads=16, display_progress=False))


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(N_DEV, max(4, len(pool) // 2))
    devset, trainset = pool[:n_dev], pool[n_dev:n_dev + N_TRAIN]
    if len(trainset) < 3:
        return program

    start = time.time()
    try:
        evaluate(program, devset)
    except Exception:
        return program
    t_full = time.time() - start

    minibatch = min(MINIBATCH, n_dev)
    t_trial = t_full * minibatch / n_dev + t_full / FULL_EVAL_STEPS + 2.0
    left = api.time_left() - 60 - 150 - t_full
    if left < 60:
        return program
    n_trials = max(3, min(40, int(left / (1.4 * t_trial))))

    try:
        best = run_mipro(program, trainset, devset, n_trials, minibatch)
    except Exception:
        try:
            best = run_copro(program, devset)
        except Exception:
            return program
    api.handover(best)
    return best
