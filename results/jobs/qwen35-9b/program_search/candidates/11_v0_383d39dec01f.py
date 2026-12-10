"""One shared predictor for all ten questions; its one instruction is proposed and chosen by MIPROv2
(zero-shot), with COPRO as a fallback.

Each question is one request through the same predictor: the image, then the shared instruction, then two
input fields:
* question: what the question means, its answers, and which earlier answer led to it;
* reply_with: the reply form.
A yes/no question asks for one digit, how many of 9 volunteers chose the first answer; digit d states the
split d/9 and (9-d)/9. Other questions list lettered vote splits, the even splits first. Values are the
expected split over the probabilities of the option tokens that have one. Each question's values are divided
by their sum and clipped. The tree is walked, and a follow-up is asked where the parent answer's share is at
least 10%.

With one predictor, an instruction optimiser has a single text to learn, and the reply form in its own field
stays fixed. The optimisation step hands over the program as written. It times one evaluation and runs
dspy.MIPROv2 with no demos, using api.proposer_lm() as prompt model and api.metric. The number of trials is
sized from the latency. If MIPROv2 fails, it runs dspy.COPRO instead, while time allows. The result is handed
over only if it scores at least as well on held-out pool galaxies and its latency, scaled to 300 galaxies,
stays well inside the scoring limit.
"""

import math
import random
import string
import time

import dspy

from search import program_api as api

IDEA = "Single shared predictor for all questions (question + reply form as input fields; digit/even-first menu readout as expected value); its one instruction tuned by MIPROv2 zero-shot, COPRO fallback."

LETTERS = string.ascii_uppercase
DIGITS = [str(d) for d in range(10)]
OF = 9
MAX_OPTIONS = min(20, api.MAX_TOP_LOGPROBS)
FOLLOW_SHARE = 0.1
SCORING_CAP = 750.0
N_CANDIDATES = 6

DESCRIBE = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy (completely round, in between, or cigar-shaped)?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "merging": "Is the galaxy merging with another galaxy or disturbed (tidal tails, debris)?",
}

INSTRUCTIONS = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Many Galaxy Zoo volunteers looked "
                "at it and answered the question given below. Volunteers often disagree, especially on small, faint "
                "or blurry galaxies, so the votes are usually split between answers. Estimate how the volunteers' "
                "votes were divided and reply exactly in the form given under reply_with, with nothing else.")

SIG = (api.GalaxyVotes
       .append("question", dspy.InputField(desc="the question the volunteers answered"), type_=str)
       .append("reply_with", dspy.InputField(desc="the form of the reply"), type_=str))


def find_parents():
    found = {}
    for (q, a), follow in api.FOLLOW_UP.items():
        for f in follow:
            found.setdefault(f, []).append((q, a))
    return found


PARENTS = find_parents()


def compositions(total, k):
    if k == 1:
        return [(total,)]
    out = []
    for first in range(total, -1, -1):
        for rest in compositions(total - first, k - 1):
            out.append((first,) + rest)
    return out


def splits(k):
    units = 1
    for u in range(1, 11):
        if math.comb(u + k - 1, k - 1) <= MAX_OPTIONS + 1:
            units = u
    comps = compositions(units, k)
    order = sorted(range(len(comps)), key=lambda i: (max(comps[i]), i))
    return [tuple(round(100 * n / units) for n in comps[i]) for i in order][:MAX_OPTIONS]


SPLITS = {q: splits(len(a)) for q, a in api.QUESTIONS.items() if len(a) > 2}


def options_of(question):
    if len(api.QUESTIONS[question]) == 2:
        return list(DIGITS)
    return list(LETTERS[:len(SPLITS[question])])


def shares_of(question):
    if len(api.QUESTIONS[question]) == 2:
        return [(d / OF, (OF - d) / OF) for d in range(len(DIGITS))]
    return [tuple(p / 100 for p in s) for s in SPLITS[question]]


def reply_form(question):
    answers = api.QUESTIONS[question]
    if len(answers) == 2:
        return ("one digit from 0 to 9 and nothing else: picture 9 of those volunteers chosen at random; how many "
                f"of the 9 answered '{answers[0]}' (the others answered '{answers[1]}')?")
    lines = []
    for i, s in enumerate(SPLITS[question]):
        parts = [f"{a} {p}%" for a, p in zip(answers, s) if p > 0]
        lines.append(f"{LETTERS[i]}) " + ", ".join(parts))
    return ("the letter of the split closest to how the votes were divided, and nothing else (answers not listed "
            "in a split got no votes in it):\n" + "\n".join(lines))


def question_text(question):
    answers = ", ".join(api.QUESTIONS[question])
    text = f"'{question}': {DESCRIBE.get(question, question)} The possible answers were: {answers}."
    if question in PARENTS:
        led = "; or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        text += f" This question was only put to volunteers who had answered {led}; think only of those volunteers."
    return text


FORMAT = {q: reply_form(q) for q in api.QUESTIONS}
QUESTION_TEXT = {q: question_text(q) for q in api.QUESTIONS}


def probabilities(reply, options):
    probs = reply
    if isinstance(reply, dict) and isinstance(reply.get("probabilities"), dict):
        probs = reply["probabilities"]
    if not isinstance(probs, dict):
        return [None] * len(options)
    out = []
    for o in options:
        p = probs.get(o)
        out.append(float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else None)
    return out


def follow_ups(question, vals):
    total = sum(v for v in vals if v is not None)
    out = []
    for a, v in zip(api.QUESTIONS[question], vals):
        if v is None or total <= 0 or v >= FOLLOW_SHARE * total:
            out += list(api.FOLLOW_UP.get((question, a), ()))
    return out


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(SIG.with_instructions(INSTRUCTIONS))

    def read(self, question, image):
        k = len(api.QUESTIONS[question])
        opts = options_of(question)
        try:
            reply = api.ask_probabilities(self.predict, image, opts, max_tokens=2,
                                          question=QUESTION_TEXT[question], reply_with=FORMAT[question])
        except Exception:
            return [None] * k
        seen = [(p, s) for p, s in zip(probabilities(reply, opts), shares_of(question)) if p is not None and p > 0]
        total = sum(p for p, _ in seen)
        if total <= 0:
            return [None] * k
        # expected split over the option-token probabilities
        return [sum(p * s[j] for p, s in seen) / total for j in range(k)]

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = self.read(q, image)
            found[q] = vals
            todo += [f for f in follow_ups(q, vals) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def score_of(res):
    s = getattr(res, "score", res)
    try:
        return float(s)
    except Exception:
        return float("-inf")


def timed(evaluate, prog):
    start = time.time()
    s = score_of(evaluate(prog))
    return s, time.time() - start


def run_mipro(program, fitset, devset, trials):
    opt = dspy.MIPROv2(metric=api.metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                       num_candidates=N_CANDIDATES, max_bootstrapped_demos=0, max_labeled_demos=0,
                       num_threads=16, verbose=False, track_stats=False)
    kwargs = dict(trainset=fitset, valset=devset, num_trials=trials, minibatch=True,
                  minibatch_size=max(2, len(devset) // 2), minibatch_full_eval_steps=5,
                  max_bootstrapped_demos=0, max_labeled_demos=0,
                  data_aware_proposer=False, fewshot_aware_proposer=False,
                  program_aware_proposer=True, tip_aware_proposer=True)
    start = time.time()
    try:
        return opt.compile(program, requires_permission_to_run=False, **kwargs)
    except TypeError:
        if time.time() - start > 5:
            raise
        return opt.compile(program, **kwargs)


def run_copro(program, devset):
    copro = dspy.COPRO(prompt_model=api.proposer_lm(), metric=api.metric, breadth=4, depth=2,
                       init_temperature=1.0, track_stats=False)
    return copro.compile(program, trainset=devset,
                         eval_kwargs=dict(num_threads=16, display_progress=False))


def optimise(program):
    api.handover(program)
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(16, max(4, len(pool) // 3))
    devset = pool[:n_dev]
    fitset = pool[n_dev:n_dev + 100]
    if not fitset:
        return program
    evaluate = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16,
                             display_progress=False, max_errors=10 * len(devset))
    try:
        base, latency = timed(evaluate, program)
    except Exception:
        return program
    latency = max(1.0, latency)

    trials = int((0.8 * api.time_left() - 200 - 2 * latency) / (1.3 * latency + 3))
    trials = min(25, trials)
    best = None
    if trials >= 3:
        try:
            best = run_mipro(program, fitset, devset, trials)
        except Exception:
            best = None
    if best is None and api.time_left() > 10 * latency + 150:
        try:
            best = run_copro(program, devset)
        except Exception:
            best = None
    if best is None or api.time_left() < 1.5 * latency + 10:
        return program
    try:
        s, took = timed(evaluate, best)
    except Exception:
        return program
    if s >= base and took * 300 / len(devset) <= SCORING_CAP:
        api.handover(best)
        return best
    return program
