"""Two calls per galaxy, each asking for five of the ten questions in their one-line format. The "upper" call
asks smooth-or-featured, disk-edge-on, has-spiral-arms, bar and bulge-size; the "lower" call asks
something-odd, how-rounded, bulge-shape, spiral-winding and spiral-arm-count. A five-line reply is easier for a
256M model to finish in the right form than a ten-line one.

Each reply is read with the standard parser, and lines it misses are read with a lenient line parser. Only the
call's own questions are kept from each reply, then each question is divided by its sum and clipped.

dspy.GEPA rewrites the two instructions in turn, with the proposer as reflection model. Its feedback for each
pool galaxy is api.metric's feedback, plus the volunteers' percentages and the values read for the questions of
the call being rewritten. GEPA runs in time-boxed rounds, and the best program is handed over after every
round."""

import random
import re
import time

import dspy

from search import program_api as api

IDEA = ("Two five-line calls (upper / lower questions of the tree); GEPA rewrites both instructions with feedback "
        "showing volunteers' percentages for that call's questions; lenient parser, normalised.")

UPPER = [q for q in api.QUESTIONS if q in ("smooth-or-featured", "disk-edge-on", "has-spiral-arms", "bar", "bulge-size")]
LOWER = [q for q in api.QUESTIONS if q not in UPPER]


def instructions(questions):
    lines = "\n".join(api.FORMAT_LINES[q] for q in questions)
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered "
            "questions about its shape. For each question below, estimate what percentage of volunteers chose "
            f"each answer. Reply with exactly these {len(questions)} lines and nothing else, in this order, "
            "replacing every N with a whole number from 0 to 100; the numbers on each line add up to 100.\n" + lines)


def clean_line(line):
    s = line.lower().replace("_", "-").replace("%", " ").replace("can't", "cant").replace("’", "'")
    s = re.sub(r"[*#`>|]", " ", s).strip()
    s = re.sub(r"^[\s\-•\d\.\)]+(?=[a-z])", "", s)
    for q in api.QUESTIONS:
        spaced = q.replace("-", " ")
        if s.startswith(spaced):
            s = q + s[len(spaced):]
            break
    for q in api.QUESTIONS:
        if s.startswith(q):
            rest = s[len(q):].strip(" :=-\t")
            for a in api.QUESTIONS[q]:
                if "-" in a:
                    rest = rest.replace(a.replace("-", " "), a)
            rest = re.sub(r"\s*[:=]\s*", "=", rest)
            rest = rest.replace(",", " ").replace(";", " ")
            return q, rest
    return None, None


def read(text):
    vals = [api.NO_VALUE] * api.N_VALUES
    if not isinstance(text, str) or not text.strip():
        return vals
    try:
        got = api.parse(text)
        if got and len(got) == api.N_VALUES:
            vals = list(got)
    except Exception:
        pass
    for line in text.splitlines():
        q, rest = clean_line(line)
        if q is None or not rest:
            continue
        sl = api.question_slice(q)
        cur = vals[sl]
        if all(v is not None for v in cur):
            continue
        try:
            new = api.parse_question(rest, q)
        except Exception:
            continue
        vals[sl] = [c if c is not None else n for c, n in zip(cur, new)]
    return vals


def group_of(pred_name):
    name = str(pred_name or "")
    if "lower" in name:
        return LOWER
    if "upper" in name:
        return UPPER
    return list(api.QUESTIONS)


def pct_lines(vals, questions):
    lines = []
    for q in questions:
        v = list(vals)[api.question_slice(q)]
        parts = [f"{a}={'?' if x is None else int(round(100 * x))}" for a, x in zip(api.QUESTIONS[q], v)]
        lines.append(f"{q}: " + " ".join(parts))
    return "\n".join(lines)


def feedback_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    m = api.metric(gold, pred, trace, pred_name, pred_trace)
    s = float(getattr(m, "score", m))
    fb = str(getattr(m, "feedback", "") or "")
    qs = group_of(pred_name)
    gold_lines = [l for l in str(gold.get("answer") or "").splitlines() if l.split(":")[0].strip() in qs]
    try:
        got = pct_lines(api.values_of(pred), qs)
    except Exception:
        got = "(nothing could be read)"
    fb += ("\nWhat the volunteers actually answered for these questions (percentages; questions nobody was asked "
           "left out):\n" + "\n".join(gold_lines) + "\nWhat was read from the model's reply (? = unreadable):\n" + got)
    return dspy.Prediction(score=s, feedback=fb)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.upper = dspy.Predict(api.GalaxyVotes.with_instructions(instructions(UPPER)))
        self.lower = dspy.Predict(api.GalaxyVotes.with_instructions(instructions(LOWER)))

    def forward(self, image):
        vals = [api.NO_VALUE] * api.N_VALUES
        for predictor, questions in ((self.upper, UPPER), (self.lower, LOWER)):
            try:
                text = api.ask(predictor, image)
            except Exception:
                text = ""
            got = read(text)
            for q in questions:
                sl = api.question_slice(q)
                vals[sl] = got[sl]
        return api.result(api.clip(api.normalise(vals)))


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(4).shuffle(pool)
    n_val = min(30, max(4, len(pool) // 4))
    valset, trainset = pool[:n_val], pool[n_val:n_val + 240]

    t0 = time.time()
    try:
        best_score = score(program, valset)
    except Exception:
        best_score = float("-inf")
    per_call = max((time.time() - t0) / max(len(valset), 1), 0.05)
    best = program
    api.handover(best)

    r = 0
    while api.time_left() > 90 and trainset:
        r += 1
        budget_s = min(api.time_left() - 60, 450.0)
        calls = int(budget_s / (per_call * 2.5))
        if calls < 2 * len(valset) + 10:
            break
        t_round = time.time()
        try:
            gepa = dspy.GEPA(metric=feedback_metric, max_metric_calls=calls, reflection_lm=api.proposer_lm(),
                             reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=r)
            candidate = gepa.compile(best.deepcopy(), trainset=trainset, valset=valset)
        except Exception:
            break
        if api.time_left() < per_call * len(valset) + 15:
            break
        try:
            s = score(candidate, valset)
        except Exception:
            s = float("-inf")
        if s > best_score:
            best, best_score = candidate, s
            api.handover(best)
        per_call = max(per_call, (time.time() - t_round) / max(calls, 1))
    api.handover(best)
    return best
