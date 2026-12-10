"""The stored single-call prompt of the earlier stage, with labelled pool galaxies placed before the question as
examples: each example is the galaxy image and its vote fractions written as whole percentages in the ten-line
format.

Earlier example-based candidates showed examples whose written answer left out the questions nobody was asked.
The small model copies the form of what it is shown, so its replies then left those lines out too, and every
line left out counts as 1/k. Here only pool galaxies that have the most questions asked (all ten where the pool
has such galaxies) can be examples, so the example the model copies is a complete ten-line answer.

The candidates are short-listed by how typical their labels are: the mean of api.galaxy_rmse over other pool
galaxies, with the candidate's own fractions in place of a prediction. This needs no model call. The short list
is then tried with the model:
 * first one example at a time;
 * then the best single example paired with each of the next best.
Each program is scored with api.metric on a held-out pool slice. The best program is handed over after every
improvement. The program with no example competes too, and a choice that would make scoring the 300 too slow is
not kept.

Replies are read with the standard parser, then lines it missed are read with a lenient line parser. Each
question is divided by its sum, then clipped."""

import math
import random
import re
import time

import dspy

from search import program_api as api

IDEA = ("Stored prompt plus 1-2 labelled examples that answer all ten questions (complete lines to copy), "
        "short-listed by label typicality and chosen by model-scored search on a pool slice; lenient parser.")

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


def demo(ex):
    return ex.copy(**{OUT: ex.answer}).with_inputs("image")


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
    random.Random(11).shuffle(pool)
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
    if not labelled:
        return best
    top = max(n_asked(ex) for ex in labelled)
    fullest = [ex for ex in labelled if n_asked(ex) == top]
    rng = random.Random(5)
    cands = rng.sample(fullest, min(300, len(fullest)))
    refs = rng.sample(rest, min(200, len(rest)))
    short = typical(cands, refs)[:20]

    waves_dev = max(math.ceil(len(devset) / 16), 1)
    waves_full = math.ceil(300 / 16)
    state = {"best": best, "score": best_score, "round": round_time}

    def attempt(demos):
        if api.time_left() < 1.5 * state["round"] + 20:
            return None
        cand = program.deepcopy()
        cand.predict.demos = demos
        t1 = time.time()
        try:
            s = score(cand, devset)
        except Exception:
            return None
        took = max(time.time() - t1, 1.0)
        state["round"] = max(state["round"], took)
        projected = took * waves_full / waves_dev
        if s > state["score"] and projected < MAX_PROJECTED_S:
            state["best"], state["score"] = cand, s
            api.handover(cand)
        return s

    singles = []
    for ex in short:
        if api.time_left() < 1.5 * state["round"] + 20:
            break
        s = attempt([demo(ex)])
        if s is not None:
            singles.append((s, ex))

    singles.sort(key=lambda t: -t[0])
    if len(singles) >= 2:
        first = singles[0][1]
        for _, other in singles[1:5]:
            if api.time_left() < 1.5 * state["round"] + 20:
                break
            attempt([demo(first), demo(other)])

    api.handover(state["best"])
    return state["best"]


# --- added for variant B (by hand, before the search; nothing above this line changed) ---------------------------
import random as _b_random
import re as _b_re

# The config of the text-route round the model's stage b adapter came from (the config of round 1 of the config search (stage b's round); fields of variant B only).
CONFIG = {'image_size': None, 'processor_kwargs': {'size': {'longest_edge': 1024}}, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0002, 'batch_size': 8, 'grad_accum': 1, 'grad_checkpoint': False, 'augment': 'flip_rot90', 'warmup_steps': 20, 'weight_decay': 0.0, 'seed': 0}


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
