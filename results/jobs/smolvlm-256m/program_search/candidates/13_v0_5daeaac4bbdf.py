"""One call per galaxy in the ten-line format, starting from the stored prompt of the earlier stage (the best
structure so far). Two changes from the GEPA candidate before it.

1. The reply is read with the standard parser first. Any question it left unread is then read line by line
   with api.parse_question, after small spelling repairs: markdown and list markers removed, spaces in
   question and answer names turned back into hyphens, "smooth: 80%" turned into "smooth=80".
2. dspy.GEPA's reflection model is given richer feedback for each pool galaxy: api.metric's own feedback, plus
   the volunteers' answer as percentages and the values read from the model's reply. It can then see how far
   the replies are from real vote fractions and rewrite the instruction to match.

Each question's values are divided by their sum and clipped. GEPA runs in time-boxed rounds from the best
program so far, and the best program is handed over after every round."""

import random
import re
import time

import dspy

from search import program_api as api

IDEA = ("Single call from the stored prompt; GEPA rewrites the instruction with feedback showing the volunteers' "
        "percentages next to the values read; lenient line parser; per-question normalised.")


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


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(1).shuffle(pool)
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
