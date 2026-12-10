"""One greedy call per question (all ten, so the tree walk leaves no scored place empty). Each call describes the
question, its answers and which volunteers were asked it, and asks for one line of percentages, read with the
per-question parser. The first question (scored for every galaxy) may hold one or two labelled pool galaxies as
examples: the image, then that galaxy's true vote percentages for this question as one line. The examples are
chosen by a timed random search scored on a held-out slice of the pool, and every improvement is handed over.
Each question's values are divided by their sum and clipped."""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Ten per-question greedy percentage lines; the first question gets 1-2 labelled pool galaxies (its line written out) chosen by timed random search on held-out pool galaxies."

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features "
                          "or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the galaxy (a ring, lens, dust lane, irregular shape, "
                     "merger or disturbance)?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "bulge-shape": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def output_name():
    try:
        return next(iter(api.GalaxyVotes.output_fields))
    except Exception:
        return "answer"


def context_of(question):
    parents = [(q, a) for (q, a), follow in api.FOLLOW_UP.items() if question in follow]
    if not parents:
        return "Every volunteer was asked this question."
    said = " or ".join(f"'{a}' to '{q}'" for q, a in parents)
    return f"Only volunteers who had answered {said} were asked it; give the shares among them."


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{HINTS.get(question, question)} The answers were: {answers}. {context_of(question)}\n"
            "Look closely at this particular image and estimate what percentage of volunteers chose each answer. "
            "Volunteers often disagree, so give realistic shares. Answer with exactly one line in this format, "
            "each N a whole number from 0 to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question])


def line_of(example, question):
    vals = example.fractions[api.question_slice(question)]
    if any(v is None for v in vals):
        return None
    parts = " ".join(f"{a}={int(round(100 * v))}" for a, v in zip(api.QUESTIONS[question], vals))
    return f"{question}: {parts}"


def demo_of(example, question):
    line = line_of(example, question)
    if line is None:
        return None
    return example.copy(**{output_name(): line})


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def one(self, lm, question, image):
        with dspy.context(lm=lm):
            reply = api.ask(self.ask[question], image)
        return api.parse_question(reply if isinstance(reply, str) else "", question)

    def forward(self, image):
        lm = api.lm()
        questions = list(api.QUESTIONS)
        with ThreadPoolExecutor(max_workers=len(questions)) as ex:
            found = dict(zip(questions, ex.map(lambda q: self.one(lm, q, image), questions)))
        return api.result(api.clip(api.normalise(api.values(found))))


def closeness(gold, pred, trace=None):
    return 1.0 - api.galaxy_rmse(gold, api.values_of(pred))


def score_of(prog, held):
    ev = dspy.Evaluate(devset=held, metric=closeness, num_threads=16, display_progress=False,
                       display_table=False, max_errors=100000)
    res = ev(prog)
    return float(getattr(res, "score", res))


def optimise(program):
    api.handover(program)
    best = program
    try:
        pool = api.pool()
        rng = random.Random(0)
        rng.shuffle(pool)
        if len(pool) < 6:
            return best
        n_held = min(40, len(pool) // 2)
        held, rest = pool[:n_held], pool[n_held:]
        first = api.FIRST_QUESTION
        usable = [e for e in rest if line_of(e, first) is not None]
        if not usable:
            return best
        sl = api.question_slice(first)
        smooth_side = [e for e in usable if e.fractions[sl][0] >= e.fractions[sl][1]] or usable
        featured_side = [e for e in usable if e.fractions[sl][1] > e.fractions[sl][0]] or usable

        t0 = time.time()
        best_score = score_of(program, held)
        per_eval = time.time() - t0 + 5.0

        trial = 0
        while api.time_left() > 1.5 * per_eval + 20:
            if trial % 3 == 0:
                chosen = [rng.choice(usable)]
            else:
                chosen = [rng.choice(smooth_side), rng.choice(featured_side)]
                rng.shuffle(chosen)
                if chosen[0].galaxy_id == chosen[1].galaxy_id:
                    chosen = chosen[:1]
            trial += 1
            demos = [d for d in (demo_of(e, first) for e in chosen) if d is not None]
            if not demos:
                continue
            cand = program.deepcopy()
            cand.ask[first].demos = demos
            t1 = time.time()
            s = score_of(cand, held)
            per_eval = max(per_eval, time.time() - t1 + 5.0)
            if s > best_score:
                best_score, best = s, cand
                api.handover(best)
    except Exception:
        pass
    api.handover(best)
    return best
