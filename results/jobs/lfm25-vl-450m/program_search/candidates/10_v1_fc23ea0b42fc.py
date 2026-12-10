"""Five calls per galaxy, in parallel: the stored-prompt ten-line call, plus one call each for four questions
(smooth-or-featured, disk-edge-on, has-spiral-arms, how-rounded) whose one-line reply replaces those questions'
values from the ten-line call. Each predictor holds its own labeled pool examples.

Candidate examples are pre-ranked without the model by how closely their own fractions, as an answer, match other
pool galaxies on the questions that predictor answers. The choice among them is then made by random search with the model in the loop on that
predictor's own squared error on held-out pool galaxies: the ten-line call is searched first on the six questions it
still answers, then the four question calls in turn. Every accepted change is handed over.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Hybrid: ten-line call plus own calls for the four big questions, each predictor's examples pre-ranked by closeness then chosen by its own held-out error."

OUT = next(iter(api.GalaxyVotes.output_fields))

SEPARATE = ("smooth-or-featured", "disk-edge-on", "has-spiral-arms", "how-rounded")

QUESTION_TEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk, or does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "how-rounded": "How rounded is the smooth galaxy?",
}


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{text}' The answers were: {answers}. Look closely at this particular galaxy and estimate what "
            "percentage of volunteers chose each answer. Answer with exactly one line in this format, each N a "
            "whole number from 0 to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question])


def answer_line(question, fractions):
    sl = api.question_slice(question)
    parts = [f"{a}={round(100 * v)}" for a, v in zip(api.QUESTIONS[question], fractions[sl])]
    return f"{question}: " + " ".join(parts)


def read_full(predictor, image):
    return api.clip(api.normalise(api.parse(api.ask(predictor, image))))


def read_question(predictor, question, image):
    vals = api.parse_question(api.ask(predictor, image), question)
    return api.clip(api.normalise(api.values({question: vals})))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.full = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q)))
                    for q in SEPARATE if q in api.QUESTIONS}

    def forward(self, image):
        lm = api.lm()
        jobs = ["*"] + list(self.ask)

        def run(job):
            with dspy.context(lm=lm):
                if job == "*":
                    return job, list(api.parse(api.ask(self.full, image)))
                return job, list(api.parse_question(api.ask(self.ask[job], image), job))

        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            got = dict(ex.map(run, jobs))
        vals = got["*"]
        for q in self.ask:
            vals[api.question_slice(q)] = got[q]
        return api.result(api.clip(api.normalise(vals)))


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


def sq_errors(vals, e, questions):
    """Squared error and cell count on the given questions, counted as the frozen scorer counts them."""
    tot, cnt = 0.0, 0
    for q in questions:
        sl = api.question_slice(q)
        gold = e.fractions[sl]
        if gold[0] is None:
            continue
        k = len(gold)
        for v, g in zip(vals[sl], gold):
            p = (1.0 / k) if v is None else min(1.0, max(0.0, v))
            tot += (p - g) ** 2
            cnt += 1
    return tot, cnt


def error(reader, devset, questions):
    res = parallel(lambda e: sq_errors(reader(e.image), e, questions), devset)
    cnt = sum(c for _, c in res)
    return sum(t for t, _ in res) / max(cnt, 1)


def mismatch(example, screen, questions):
    tot, cnt = 0.0, 0
    for s in screen:
        t, c = sq_errors(list(example.fractions), s, questions)
        tot += t
        cnt += c
    return tot / max(cnt, 1)


def split(items, ndev):
    return items[:ndev], items[ndev:2 * ndev], items[2 * ndev:]


def candidates(rest, questions, top):
    if len(rest) >= 40:
        half = len(rest) // 2
        cands, screen = rest[:half][:400], rest[half:][:150]
    else:
        cands, screen = rest, rest
    return sorted(cands, key=lambda e: mismatch(e, screen, questions))[:top]


def search(best):
    start = api.time_left()
    pool = api.pool()
    rng = random.Random(5)
    rng.shuffle(pool)
    others = [q for q in api.QUESTIONS if q not in best.ask]

    # Phase 1: examples of the ten-line call, judged on the questions it still answers.
    ndev = min(24, max(2, len(pool) // 4))
    dev1, dev2, rest = split(pool, ndev)
    complete = [e for e in rest if all(v is not None for v in e.fractions)] or rest
    if complete:
        demos = [e.copy(**{OUT: e.answer}).with_inputs("image") for e in candidates(complete, others, 16)]
        t0 = time.time()
        b1 = error(lambda img: read_full(best.full, img), dev1, others)
        b2 = error(lambda img: read_full(best.full, img), dev2, others)
        cost = max((time.time() - t0) / 2, 1.0)
        i = 0
        while demos and api.time_left() > 0.55 * start and i < 10000:
            k = 1 + i % 3
            chosen = demos[:k] if i < 3 else rng.sample(demos, min(k, len(demos)))
            i += 1
            if api.time_left() < cost * (1 + k) * 3 + 20:
                break
            cand = best.full.deepcopy()
            cand.demos = list(chosen)
            try:
                s1 = error(lambda img: read_full(cand, img), dev1, others)
                if s1 >= b1:
                    continue
                s2 = error(lambda img: read_full(cand, img), dev2, others)
            except Exception:
                continue
            if s1 + s2 < b1 + b2:
                b1, b2 = s1, s2
                best.full = cand
                api.handover(best.deepcopy())

    # Phase 2: each question call's own examples, judged on that question alone.
    plan, scores = {}, {}
    for q in best.ask:
        sl = api.question_slice(q)
        asked = [e for e in pool if e.fractions[sl][0] is not None]
        m = min(16, len(asked) // 3)
        if m < 2:
            continue
        d1, d2, restq = split(asked, m)
        if not restq:
            continue
        demos = [e.copy(**{OUT: answer_line(q, e.fractions)}).with_inputs("image")
                 for e in candidates(restq, [q], 12)]
        plan[q] = (d1, d2, demos)
    t0 = time.time()
    for q, (d1, d2, _) in list(plan.items()):
        if api.time_left() < 40:
            break
        try:
            scores[q] = (error(lambda img, q=q: read_question(best.ask[q], q, img), d1, [q]),
                         error(lambda img, q=q: read_question(best.ask[q], q, img), d2, [q]))
        except Exception:
            continue
    cost = max((time.time() - t0) / max(2 * len(scores), 1), 1.0)
    order = [q for q in plan if q in scores]
    i = 0
    while order and i < 10000:
        q = order[i % len(order)]
        rnd = i // len(order)
        i += 1
        d1, d2, demos = plan[q]
        k = 2 if rnd % 3 == 2 else 1
        if api.time_left() < cost * (1 + k) * 3 + 20:
            break
        chosen = demos[rnd:rnd + 1] if rnd < 3 else rng.sample(demos, min(k, len(demos)))
        if not chosen:
            continue
        cand = best.ask[q].deepcopy()
        cand.demos = list(chosen)
        try:
            s1 = error(lambda img: read_question(cand, q, img), d1, [q])
            if s1 >= scores[q][0]:
                continue
            if api.time_left() < cost * (1 + k) * 1.5 + 10:
                break
            s2 = error(lambda img: read_question(cand, q, img), d2, [q])
        except Exception:
            continue
        if s1 + s2 < scores[q][0] + scores[q][1]:
            scores[q] = (s1, s2)
            best.ask[q] = cand
            api.handover(best.deepcopy())


def optimise(program):
    api.handover(program)
    best = program.deepcopy()
    try:
        search(best)
    except Exception:
        pass
    api.handover(best)
    return best
