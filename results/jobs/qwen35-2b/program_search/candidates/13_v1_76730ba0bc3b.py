"""The single call of the earlier stage (stored prompt, ten-line format, standard parser) with five or six
labelled pool galaxies placed before the question as user/assistant turns. Three or four labelled examples were
the best so far, but the model's mean answers stayed far from the volunteers' (constant-answer RMSE 0.3004). So the
example sets here are larger and are drawn to cover the main kinds of galaxy: one whose volunteers mostly said
smooth, one mostly featured, one mostly edge-on disk, and the rest at random. Every third draw is fully random.
Each set is made by dspy.LabeledFewShot and scored with api.metric on 48 held-out pool galaxies. The first set is
handed over, then each set that beats it, for as long as the clock allows. Replies are divided per question by
their sum and clipped."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Stored single call plus 5-6 labelled example galaxies drawn to cover smooth / featured / edge-on kinds, sets chosen by random search on 48 pool galaxies."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def as_demo(ex, out_name):
    if out_name != "answer":
        ex = ex.copy(**{out_name: ex.answer})
    return ex.with_inputs("image")


def score_of(result):
    try:
        return float(result.score)
    except AttributeError:
        return float(result)


def make_evaluate(valset):
    try:
        return dspy.Evaluate(devset=valset, metric=api.metric, num_threads=16, display_progress=False,
                             max_errors=10 * len(valset) + 10)
    except TypeError:
        return dspy.Evaluate(devset=valset, metric=api.metric, num_threads=16, display_progress=False)


def top_answer(ex, question):
    if question not in api.QUESTIONS:
        return None
    try:
        fr = ex.fractions
    except AttributeError:
        return None
    if fr is None:
        return None
    vals = list(fr[api.question_slice(question)])
    if not vals or any(v is None for v in vals):
        return None
    best = max(range(len(vals)), key=lambda i: vals[i])
    return api.QUESTIONS[question][best]


def kind(ex):
    first = top_answer(ex, api.FIRST_QUESTION)
    if first is None:
        return "other"
    names = api.QUESTIONS[api.FIRST_QUESTION]
    if len(names) > 1 and first == names[1]:
        edge = top_answer(ex, "disk-edge-on")
        if edge is not None and edge == api.QUESTIONS["disk-edge-on"][0]:
            return "edge-on"
    return first


def draw(rng, kinds, n, k, mixed):
    chosen = []
    if mixed:
        names = api.QUESTIONS[api.FIRST_QUESTION]
        wanted = [names[0]] + ([names[1]] if len(names) > 1 else []) + ["edge-on"]
        for name in wanted:
            idx = kinds.get(name) or []
            if idx and len(chosen) < k:
                chosen.append(rng.choice(idx))
    rest = [i for i in range(n) if i not in chosen]
    chosen += rng.sample(rest, max(0, min(k - len(chosen), len(rest))))
    rng.shuffle(chosen)
    return chosen


def optimise(program):
    api.handover(program)
    out_name = list(api.GalaxyVotes.output_fields.keys())[0]
    pool = [as_demo(ex, out_name) for ex in api.pool()]
    random.Random(13).shuffle(pool)
    n = len(pool)
    short = api.time_left() < 600 or n < 100
    if short:
        valset, trainset = pool[:6], pool[6:]
    else:
        valset, trainset = pool[:48], pool[48:1048]
    if len(trainset) < 5 or not valset:
        return program
    evaluate = make_evaluate(valset)

    kinds = {}
    for i, ex in enumerate(trainset):
        try:
            name = kind(ex)
        except Exception:
            name = "other"
        kinds.setdefault(name, []).append(i)

    rng = random.Random(17)
    best, best_score, per_eval = program, None, None
    i, failures = 0, 0
    while failures < 5:
        need = per_eval * 1.3 + 20.0 if per_eval else 30.0
        if api.time_left() < need:
            break
        k = 6 if i % 2 == 0 else 5
        mixed = i % 3 != 2
        i += 1
        idx = draw(rng, kinds, len(trainset), k, mixed)
        if not idx:
            break
        try:
            cand = dspy.LabeledFewShot(k=len(idx)).compile(program, trainset=[trainset[j] for j in idx],
                                                           sample=False)
        except Exception:
            failures += 1
            continue
        t0 = time.time()
        try:
            s = score_of(evaluate(cand))
        except Exception:
            failures += 1
            continue
        dt = time.time() - t0
        per_eval = dt if per_eval is None else max(per_eval, dt)
        if best_score is None or s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
