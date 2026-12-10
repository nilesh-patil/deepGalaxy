"""The single call of the earlier stage (stored prompt, ten-line format, standard parser) with three labelled
pool galaxies placed before the question as user and assistant turns. The model then sees real, split vote
fractions. Two sentences are added to the stored prompt. One says that a follow-up question's percentages are
among the volunteers who were asked it. The other says the votes are usually split between the answers.

Each candidate example set is made by dspy.LabeledFewShot. Two of every three draws hold one mostly-smooth galaxy,
one mostly-featured galaxy and one at random; every third draw is fully random. Sets are scored with api.metric on
64 held-out pool galaxies, more than before, so the pick is less driven by noise. The best example set is handed
over each time it improves. The zero-shot program is never kept over an example set. Three examples keep scoring
near 500 s; five or six were too slow. Replies are divided per question by their sum and clipped."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Stored prompt + conditional/split framing + 3 labelled example galaxies (kind-covering draws), sets chosen by random search on 64 held-out pool galaxies."

EXTRA = ("\nFor a follow-up question, give the percentages among the volunteers who were asked it, as if the "
         "earlier answer that leads to it were true. Volunteers often disagree, so the votes are usually split "
         "between the answers rather than all given to one. Write only the ten answer lines.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = (api.stored_prompt() or api.SEED_INSTRUCTIONS) + EXTRA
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


def make_evaluate(devset):
    try:
        return dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False,
                             max_errors=10 * len(devset) + 10)
    except TypeError:
        return dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)


def first_answer(ex):
    try:
        fr = ex.fractions
    except AttributeError:
        return None
    if fr is None:
        return None
    vals = list(fr[api.question_slice(api.FIRST_QUESTION)])
    if not vals or any(v is None for v in vals):
        return None
    best = max(range(len(vals)), key=lambda i: vals[i])
    return api.QUESTIONS[api.FIRST_QUESTION][best]


def draw(rng, kinds, n, k, mixed):
    chosen = []
    if mixed:
        names = api.QUESTIONS[api.FIRST_QUESTION]
        for name in names[:2]:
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
    random.Random(41).shuffle(pool)
    n = len(pool)
    short = api.time_left() < 600 or n < 100
    if short:
        devset, trainset = pool[:6], pool[6:]
    else:
        devset, trainset = pool[:64], pool[64:1064]
    if len(trainset) < 3 or not devset:
        return program
    evaluate = make_evaluate(devset)

    kinds = {}
    for i, ex in enumerate(trainset):
        try:
            name = first_answer(ex)
        except Exception:
            name = None
        kinds.setdefault(name or "other", []).append(i)

    rng = random.Random(43)
    best, best_score, per_eval = program, None, None
    i, failures = 0, 0
    while failures < 5:
        need = per_eval * 1.3 + 20.0 if per_eval else 30.0
        if api.time_left() < need:
            break
        mixed = i % 3 != 2
        i += 1
        idx = draw(rng, kinds, len(trainset), 3, mixed)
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
