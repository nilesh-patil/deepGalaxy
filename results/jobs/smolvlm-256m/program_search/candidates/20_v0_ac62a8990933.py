"""One call per galaxy in the ten-line format, starting from the stored prompt of the earlier stage. The earlier
MIPROv2 candidate started from an explicit instruction that this model never answered in a readable form, and
ran zero-shot. Here MIPROv2 starts from the stored prompt, which does get readable replies. It searches jointly
over:
 * instruction candidates written by the proposer;
 * example sets, at most one labelled and one bootstrapped example.
The labelled examples come only from pool galaxies with the most questions asked, so an example shows a
complete ten-line answer. The search is a Bayesian search on pool minibatches with api.metric. The number of
trials is sized from the measured speed.

The base program is handed over first. MIPROv2's program replaces it only if it scores better on a separate
held-out pool slice. If MIPROv2 cannot run, the remaining time tries the three most typical complete examples
instead (label typicality, no model call to rank them). Replies are read with the standard parser, then a
lenient line parser. Each question is divided by its sum, then clipped."""

import math
import random
import re
import time

import dspy

from search import program_api as api

IDEA = ("MIPROv2 joint search over proposer-written instructions and 1 labelled + 1 bootstrapped example "
        "(complete-answer galaxies only), from the stored prompt; kept only if better on a held-out pool slice.")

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


def run_mipro(program, trainset, valset, num_trials, n_cand, minibatch_size):
    base = dict(trainset=trainset, valset=valset, num_trials=num_trials, max_bootstrapped_demos=1,
                max_labeled_demos=1, minibatch=True, minibatch_size=minibatch_size,
                minibatch_full_eval_steps=5, program_aware_proposer=True, data_aware_proposer=False,
                tip_aware_proposer=True, fewshot_aware_proposer=True)
    attempts = [dict(base, requires_permission_to_run=False), base,
                dict(trainset=trainset, valset=valset, num_trials=num_trials, max_bootstrapped_demos=1,
                     max_labeled_demos=1, minibatch_size=minibatch_size, data_aware_proposer=False)]
    last = None
    for kwargs in attempts:
        mipro = dspy.MIPROv2(metric=api.metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                             num_candidates=n_cand, num_threads=16, seed=0)
        try:
            return mipro.compile(program.deepcopy(), **kwargs)
        except TypeError as err:
            last = err
            continue
    raise last if last else RuntimeError("MIPROv2 did not run")


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(13).shuffle(pool)
    n_hold = min(32, max(4, len(pool) // 4))
    hold, rest = pool[:n_hold], pool[n_hold:]
    n_val = min(32, max(4, len(rest) // 3))
    valset, others = rest[:n_val], rest[n_val:]

    labelled = [ex for ex in others if ex.get("answer")]
    fullest = []
    if labelled:
        top = max(n_asked(ex) for ex in labelled)
        fullest = [ex for ex in labelled if n_asked(ex) == top]
    trainset = [ex.copy(**{OUT: ex.answer}).with_inputs("image") for ex in fullest[:80]]

    best = program
    t0 = time.time()
    try:
        best_score = score(program, hold)
    except Exception:
        best_score = float("-inf")
    hold_waves = max(math.ceil(len(hold) / 16), 1)
    took0 = max(time.time() - t0, 1.0)
    wave = max(took0 / hold_waves, 1.0) * 1.6
    api.handover(best)

    mipro_ok = False
    budget = api.time_left() - 2.0 * wave * hold_waves - 200
    if budget > 0 and len(trainset) >= 2:
        minibatch_size = min(12, len(valset))
        full_waves = math.ceil(len(valset) / 16)
        trial_waves = math.ceil(minibatch_size / 16)
        num_trials = int((budget / wave - full_waves) / (trial_waves + full_waves / 5.0))
        num_trials = max(3, min(30, num_trials))
        n_cand = max(3, min(8, num_trials // 2))
        try:
            cand = run_mipro(program, trainset, valset, num_trials, n_cand, minibatch_size)
            mipro_ok = True
        except Exception:
            cand = None
        if cand is not None and api.time_left() > wave * hold_waves + 10:
            t1 = time.time()
            try:
                s = score(cand, hold)
            except Exception:
                s = float("-inf")
            took = max(time.time() - t1, 1.0)
            if s > best_score and took * math.ceil(300 / 16) / hold_waves < MAX_PROJECTED_S:
                best, best_score = cand, s
                api.handover(best)

    if not mipro_ok and fullest:
        rng = random.Random(5)
        short = typical(rng.sample(fullest, min(300, len(fullest))), rng.sample(rest, min(200, len(rest))))[:3]
        for ex in short:
            if api.time_left() < 2.0 * wave * hold_waves + 20:
                break
            c = program.deepcopy()
            c.predict.demos = [ex.copy(**{OUT: ex.answer}).with_inputs("image")]
            t1 = time.time()
            try:
                s = score(c, hold)
            except Exception:
                continue
            took = max(time.time() - t1, 1.0)
            if s > best_score and took * math.ceil(300 / 16) / hold_waves < MAX_PROJECTED_S:
                best, best_score = c, s
                api.handover(best)

    api.handover(best)
    return best
