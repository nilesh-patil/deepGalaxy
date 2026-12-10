"""One call per question (all ten asked in parallel; questions nobody was asked are not scored). Each question's
values are the plain mean of one or two calls. Each call is zero-shot or holds one labeled pool galaxy with only that
question's vote fractions written out as one line. Each reply is divided by its question sum and clipped; so is the
mean.

In the optimisation step, each question has its own held-out pool galaxies where it was asked. For each question,
the zero-shot call and single-example calls are run once on them, in rounds over the questions, and their replies
and latencies are cached. Candidate examples are pool galaxies whose own fractions for that question best fit
others, interleaved with random ones. For each question the configurations are scored on the cache: one example,
zero-shot plus one example, or two examples. A configuration counts only if it beats zero-shot on both halves of
that question's held-out set.

The configurations are then allocated greedily by gain per added image, with each gain weighted by how often the
question is asked. The allowance of added images and calls comes from a sequential timing of the zero-shot program,
so that scoring stays far from the limit (the earlier per-question program took 1065 s). A last sequential timing
drops the least useful configurations while the projection is still too long.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Ten one-line percentage calls; each question answered by the plain mean of one or two zero-shot/single-example calls chosen from cached held-out replies, under a measured scoring-time budget."

OUT = next(iter(api.GalaxyVotes.output_fields))
ZERO = "zero"
TARGET = 700.0
HARD_LIMIT = 800.0

QUESTION_TEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk, or does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{text}' The answers were: {answers}. Look closely at this particular galaxy and estimate what "
            "percentage of volunteers chose each answer. Answer with exactly one line in this format, each N a "
            "whole number from 0 to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question])


def signature(question):
    return api.GalaxyVotes.with_instructions(instructions(question))


def answer_line(question, fractions):
    sl = api.question_slice(question)
    parts = [f"{a}={round(100 * v)}" for a, v in zip(api.QUESTIONS[question], fractions[sl])]
    return f"{question}: " + " ".join(parts)


def read(predictor, question, image):
    try:
        vals = api.parse_question(api.ask(predictor, image), question)
    except Exception:
        vals = [api.NO_VALUE] * len(api.QUESTIONS[question])
    return api.clip(api.normalise(api.values({question: vals})))


def combine(lists):
    return api.clip(api.normalise(api.mean(lists)))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.first = {q: dspy.Predict(signature(q)) for q in api.QUESTIONS}
        self.second = {q: dspy.Predict(signature(q)) for q in api.QUESTIONS}

    def forward(self, image):
        jobs = [(q, self.first[q]) for q in api.QUESTIONS]
        jobs += [(q, self.second[q]) for q in api.QUESTIONS if self.second[q].demos]
        lm = api.lm()

        def run(job):
            q, p = job
            with dspy.context(lm=lm):
                return read(p, q, image)

        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            lists = list(ex.map(run, jobs))
        return api.result(combine(lists))


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


def timed_read(predictor, question, image):
    t0 = time.time()
    vals = read(predictor, question, image)
    return vals, time.time() - t0


def q_sq(vals, gold, k):
    return sum((((1.0 / k) if v is None else v) - g) ** 2 for v, g in zip(vals, gold))


def mismatch(e, screen, sl, k):
    return sum(q_sq(e.fractions[sl], s.fractions[sl], k) for s in screen) / max(len(screen), 1)


def seq_projection(program, galaxies):
    t0 = time.time()
    for e in galaxies:
        program(image=e.image)
    return 300.0 * (time.time() - t0) / max(len(galaxies), 1)


def make_plan(pool, rng):
    plan = {}
    for q in api.QUESTIONS:
        sl = api.question_slice(q)
        k = len(api.QUESTIONS[q])
        asked = [e for e in pool if e.fractions[sl][0] is not None]
        m = min(32, len(asked) // 3)
        if m < 2:
            continue
        dev, rest = asked[:m], asked[m:]
        if len(rest) >= 60:
            cands, screen = rest[:-80][:300], rest[-80:]
        else:
            cands, screen = rest, rest
        ranked = sorted(cands, key=lambda e: mismatch(e, screen, sl, k))
        top, others = ranked[:16], ranked[16:]
        rng.shuffle(others)
        order = []
        while top or others:
            order += top[:2]
            top = top[2:]
            order += others[:1]
            others = others[1:]
        plan[q] = {"dev": dev, "order": order, "pos": 0, "cache": {}, "demos": {},
                   "share": len(asked) / max(len(pool), 1)}
    return plan


def run_candidate(P, q, key, demo):
    pred = dspy.Predict(signature(q))
    if demo is not None:
        pred.demos = [demo]
    res = parallel(lambda g: timed_read(pred, q, g.image), P["dev"])
    P["cache"][key] = [v for v, _ in res]
    if demo is not None:
        P["demos"][key] = demo


def options(P, q):
    cache = P["cache"]
    if ZERO not in cache:
        return []
    sl = api.question_slice(q)
    k = len(api.QUESTIONS[q])
    dev = P["dev"]
    n = len(dev)

    def err(keys, idx):
        idx = list(idx)
        tot = 0.0
        for j in idx:
            vals = combine([cache[c][j] for c in keys])[sl]
            tot += q_sq(vals, dev[j].fractions[sl], k)
        return tot / max(len(idx), 1)

    halves = [range(0, n // 2), range(n // 2, n)] if n >= 4 else [range(n)]
    base = [err([ZERO], ix) for ix in halves]
    base_all = err([ZERO], range(n))
    demo_keys = [c for c in cache if c != ZERO]
    singles = sorted(demo_keys, key=lambda c: err([c], range(n)))[:6]
    configs = [([c], 1, 0) for c in demo_keys]
    configs += [([ZERO, c], 2, 1) for c in singles]
    configs += [([a, b], 3, 1) for i, a in enumerate(singles) for b in singles[i + 1:]]
    out = []
    for keys, cost, calls in configs:
        parts = [err(keys, ix) for ix in halves]
        if all(p < b - 1e-4 for p, b in zip(parts, base)):
            gain = (base_all - err(keys, range(n))) * P["share"]
            if gain > 0:
                out.append((gain, cost, calls, keys))
    return out


def allocate(plan, img_budget, call_budget):
    items = []
    for q, P in plan.items():
        for gain, cost, calls, keys in options(P, q):
            items.append((gain / cost, gain, cost, calls, q, keys))
    items.sort(key=lambda t: -t[0])
    choice, gains, imgs, ncalls = {}, {}, 0, 0
    for _, gain, cost, calls, q, keys in items:
        if q in choice:
            continue
        if imgs + cost > img_budget or ncalls + calls > call_budget:
            continue
        choice[q] = keys
        gains[q] = gain
        imgs += cost
        ncalls += calls
    return choice, gains


def build(plan, choice):
    prog = Program()
    for q, keys in choice.items():
        P = plan[q]
        if keys[0] != ZERO:
            prog.first[q].demos = [P["demos"][keys[0]]]
        if len(keys) > 1:
            prog.second[q].demos = [P["demos"][keys[1]]]
    return prog


def search(state):
    pool = api.pool()
    rng = random.Random(43)
    rng.shuffle(pool)
    plan = make_plan(pool, rng)
    if not plan:
        return
    check = pool[-6:]
    try:
        p0 = seq_projection(Program(), check[:4])
    except Exception:
        p0 = TARGET
    per_img = max(p0 / 10.0, 1e-6)
    img_budget = int(max(0.0, TARGET - p0) / per_img)
    img_budget = max(0, min(10, img_budget))
    call_budget = 3 if p0 < 450 else (1 if p0 < 600 else 0)
    if img_budget == 0:
        return

    def update():
        choice, gains = allocate(plan, img_budget, call_budget)
        if choice != state["choice"]:
            state["choice"], state["gains"] = choice, gains
            state["best"] = build(plan, choice)
            api.handover(state["best"])

    per_cand = None
    rnd = 0
    stop = False
    while not stop:
        progressed = False
        for q, P in plan.items():
            reserve = 150.0 + (per_cand if per_cand is not None else 20.0)
            if api.time_left() < reserve:
                stop = True
                break
            if rnd == 0:
                key, demo = ZERO, None
            else:
                if P["pos"] >= len(P["order"]):
                    continue
                e = P["order"][P["pos"]]
                P["pos"] += 1
                key = P["pos"]
                demo = e.copy(**{OUT: answer_line(q, e.fractions)}).with_inputs("image")
            t0 = time.time()
            try:
                run_candidate(P, q, key, demo)
            except Exception:
                continue
            spent = time.time() - t0
            per_cand = spent if per_cand is None else max(0.8 * per_cand, spent)
            progressed = True
        rnd += 1
        if rnd > 1:
            update()
        if not progressed and rnd > 1:
            break
    update()

    while state["choice"] and api.time_left() > 45:
        try:
            proj = seq_projection(state["best"], check)
        except Exception:
            break
        if proj <= HARD_LIMIT:
            break
        weakest = min(state["choice"], key=lambda q: state["gains"].get(q, 0.0))
        choice = dict(state["choice"])
        del choice[weakest]
        state["choice"] = choice
        state["best"] = build(plan, choice)
        api.handover(state["best"])


def optimise(program):
    api.handover(program)
    state = {"best": program, "choice": {}, "gains": {}}
    try:
        search(state)
    except Exception:
        pass
    return state["best"]
