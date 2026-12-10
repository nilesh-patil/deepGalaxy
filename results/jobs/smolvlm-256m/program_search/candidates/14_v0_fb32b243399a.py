"""The stored single-call prompt, with one labelled pool galaxy placed before the question as an example: its
image and its vote fractions written as whole percentages in the ten-line format.

A 256M model leans hard on any example it is shown, so which example it sees matters most. Candidates are
short-listed from the pool by how typical their labels are: the mean of api.galaxy_rmse over other pool
galaxies, with the candidate's own fractions in place of a prediction. No model call is needed for this. The
short-listed galaxies are then tried one by one, most typical first: dspy.LabeledFewShot(k=1) places each as
the example, and the program is scored with api.metric on a held-out pool slice. The best program is handed
over after every improvement, and one with no example competes as well.

Replies are read with the standard parser, and lines it misses are read with a lenient line parser. Each
question is divided by its sum, then clipped. A change that would make scoring the 300 too slow is not kept."""

import math
import random
import re
import time

import dspy

from search import program_api as api

IDEA = ("Stored single-call prompt plus one labelled pool galaxy as example, short-listed by how typical its labels "
        "are and picked by LabeledFewShot rounds scored with the model on a pool slice; lenient parser, normalised.")

OUT = list(api.GalaxyVotes.output_fields.keys())[0]
MAX_PROJECTED_S = 1000.0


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


def shortlist(cands, refs, n_keep):
    ranked = []
    for c in cands:
        vals = list(c.fractions)
        errs = [api.galaxy_rmse(r, vals) for r in refs if r.galaxy_id != c.galaxy_id]
        if errs:
            ranked.append((sum(errs) / len(errs), c))
    ranked.sort(key=lambda t: t[0])
    return [c for _, c in ranked[:n_keep]]


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(0).shuffle(pool)
    n_dev = min(48, max(4, len(pool) // 3))
    devset, rest = pool[:n_dev], pool[n_dev:]

    best = program
    t0 = time.time()
    try:
        best_score = score(program, devset)
    except Exception:
        best_score = float("-inf")
    round_time = max(time.time() - t0, 1.0)
    api.handover(best)

    labelled = [ex for ex in rest if ex.get("answer")]
    rng = random.Random(5)
    cands = rng.sample(labelled, min(400, len(labelled)))
    refs = rng.sample(rest, min(200, len(rest)))
    short = shortlist(cands, refs, 30)
    demos = [ex.copy(**{OUT: ex.answer}).with_inputs("image") for ex in short]

    waves_dev = max(math.ceil(len(devset) / 16), 1)
    waves_full = math.ceil(300 / 16)
    for d in demos:
        if api.time_left() < 1.5 * round_time + 20:
            break
        t1 = time.time()
        try:
            cand = dspy.LabeledFewShot(k=1).compile(program.deepcopy(), trainset=[d])
            s = score(cand, devset)
        except Exception:
            continue
        took = max(time.time() - t1, 1.0)
        round_time = max(round_time, took)
        projected = took * waves_full / waves_dev
        if s > best_score and projected < MAX_PROJECTED_S:
            best, best_score = cand, s
            api.handover(best)
    api.handover(best)
    return best
