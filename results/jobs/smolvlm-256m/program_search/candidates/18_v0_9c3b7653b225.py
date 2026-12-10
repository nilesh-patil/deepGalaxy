"""One call per galaxy in the ten-line format, starting from the stored prompt of the earlier stage.

The optimisation step has two parts.
 1. A choice of example. The program with no example is scored against the same program holding one of three
    pool galaxies as its example. These galaxies have the most questions asked and the most typical labels:
    mean api.galaxy_rmse over other pool galaxies, with no model call. Each is scored with api.metric on a pool
    slice.
 2. dspy.GEPA then rewrites the instruction text, with the proposer as reflection model. The example chosen in
    part 1 stays in place, because GEPA changes instructions only. GEPA reads api.metric's feedback plus the
    volunteers' percentages and the values read from the reply. It runs in time-boxed rounds from the best
    program so far, and the best program is handed over after every round.

Replies are read with the standard parser, then with a lenient line parser for lines it missed. Each question
is divided by its sum, then clipped."""

import math
import random
import re
import time

import dspy

from search import program_api as api

IDEA = ("GEPA rewrites the stored single-call instruction with gold-percentage feedback, on top of an anchoring "
        "complete example (or none) chosen first on a pool slice; lenient parser, normalised.")

OUT = list(api.GalaxyVotes.output_fields.keys())[0]
MAX_PROJECTED_S = 950.0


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


def n_asked(ex):
    fr = list(ex.fractions)
    return sum(1 for q in api.QUESTIONS if all(v is not None for v in fr[api.question_slice(q)]))


def pct_lines(vals):
    lines = []
    for q in api.QUESTIONS:
        v = list(vals)[api.question_slice(q)]
        parts = [f"{a}={'?' if x is None else int(round(100 * x))}" for a, x in zip(api.QUESTIONS[q], v)]
        lines.append(f"{q}: " + " ".join(parts))
    return "\n".join(lines)


def feedback_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    m = api.metric(gold, pred, trace, pred_name, pred_trace)
    s = float(getattr(m, "score", m))
    fb = str(getattr(m, "feedback", "") or "")
    try:
        got = pct_lines(api.values_of(pred))
    except Exception:
        got = "(nothing could be read)"
    fb += ("\nWhat the volunteers actually answered (percentages; questions nobody was asked left out):\n"
           + str(gold.get("answer") or "") + "\nWhat was read from the model's reply (? = unreadable):\n" + got)
    return dspy.Prediction(score=s, feedback=fb)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        try:
            text = api.ask(self.predict, image)
        except Exception:
            text = ""
        return api.result(api.clip(api.normalise(read(text))))


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def typical(cands, refs):
    ranked = []
    for c in cands:
        vals = list(c.fractions)
        errs = [api.galaxy_rmse(r, vals) for r in refs if r.galaxy_id != c.galaxy_id]
        if errs:
            ranked.append((sum(errs) / len(errs), c))
    ranked.sort(key=lambda t: t[0])
    return [c for _, c in ranked]


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(1).shuffle(pool)
    n_val = min(30, max(4, len(pool) // 4))
    valset, trainset = pool[:n_val], pool[n_val:n_val + 240]
    rest = pool[n_val:]

    t0 = time.time()
    try:
        best_score = score(program, valset)
    except Exception:
        best_score = float("-inf")
    took0 = max(time.time() - t0, 1.0)
    per_call = max(took0 / max(len(valset), 1), 0.05)
    best = program
    api.handover(best)

    waves_dev = max(math.ceil(len(valset) / 16), 1)
    waves_full = math.ceil(300 / 16)
    labelled = [ex for ex in rest if ex.get("answer")]
    if labelled:
        top = max(n_asked(ex) for ex in labelled)
        fullest = [ex for ex in labelled if n_asked(ex) == top]
        rng = random.Random(5)
        short = typical(rng.sample(fullest, min(300, len(fullest))), rng.sample(rest, min(200, len(rest))))[:3]
        for ex in short:
            if api.time_left() < 400:
                break
            cand = program.deepcopy()
            cand.predict.demos = [ex.copy(**{OUT: ex.answer}).with_inputs("image")]
            t1 = time.time()
            try:
                s = score(cand, valset)
            except Exception:
                continue
            took = max(time.time() - t1, 1.0)
            if s > best_score and took * waves_full / waves_dev < MAX_PROJECTED_S:
                best, best_score = cand, s
                per_call = max(per_call, took / max(len(valset), 1))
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
