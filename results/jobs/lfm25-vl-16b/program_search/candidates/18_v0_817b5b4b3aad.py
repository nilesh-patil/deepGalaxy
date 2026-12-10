"""One short multiple-choice call per question (all ten). The probability of each answer's letter is read as that
answer's value. Each question's values are divided by their sum and clipped. A letter without a probability stays
without a value.

The optimisation step chooses examples one question at a time, scored by that question's error on 80 held-out pool
galaxies. Each question gets an equal share of the time. A question's predictor may first take one labelled pool
galaxy: its image, then the letter of the answer most of its volunteers chose. The candidates are clear and
ambiguous galaxies of every majority answer. If one example helped, a second example from another answer is tried
next to it, one candidate per other answer. The program is handed over after each question. A final timing check
cuts every question back to its first example if scoring the 300 with two would run long."""

import random
import string
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Ten letter-probability calls; per question a greedy choice of up to two labelled pool examples (majority letter, clear and ambiguous candidates, second from another answer) on 80 held-out pool galaxies."

LETTERS = string.ascii_uppercase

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

DESC = {
    "smooth-or-featured": {"smooth": "smooth and rounded, no sign of a disk or features",
                           "featured-or-disk": "shows features or a disk",
                           "artifact": "a star or an image artifact, not a galaxy"},
    "disk-edge-on": {"yes": "a disk seen exactly edge-on", "no": "not edge-on"},
    "has-spiral-arms": {"yes": "spiral arms are visible", "no": "no spiral arms"},
    "bar": {"yes": "a bar through the centre", "no": "no bar"},
    "bulge-size": {"no": "no bulge", "no-bulge": "no bulge", "just-noticeable": "a just noticeable bulge",
                   "obvious": "an obvious bulge", "dominant": "a dominant bulge"},
    "something-odd": {"yes": "something odd is present", "no": "nothing odd"},
    "how-rounded": {"round": "completely round", "completely-round": "completely round",
                    "in-between": "in between round and cigar-shaped", "cigar-shaped": "cigar-shaped, long and thin"},
    "bulge-shape": {"round": "a rounded bulge", "rounded": "a rounded bulge", "boxy": "a boxy bulge",
                    "no-bulge": "no bulge", "none": "no bulge"},
    "spiral-winding": {"tight": "tightly wound arms", "medium": "medium wound arms", "loose": "loosely wound arms"},
    "spiral-arm-count": {"1": "one arm", "2": "two arms", "3": "three arms", "4": "four arms",
                         "more-than-4": "more than four arms", "cant-tell": "the number of arms cannot be told"},
}


def describe(question, answer):
    return DESC.get(question, {}).get(answer, answer)


def context_of(question):
    parents = [(q, a) for (q, a), follow in api.FOLLOW_UP.items() if question in follow]
    if not parents:
        return "Every volunteer was asked this question."
    said = " or ".join(f"'{describe(q, a)}' to the question '{q}'" for q, a in parents)
    return f"This question was asked only of volunteers who had answered {said}."


def letters_of(question):
    return list(LETTERS[:len(api.QUESTIONS[question])])


def instruction(question):
    lines = "\n".join(f"{letter}) {b} ({describe(question, b)})"
                      for letter, b in zip(letters_of(question), api.QUESTIONS[question]))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{HINTS.get(question, question)} {context_of(question)}\nThe possible answers were:\n{lines}\n"
            "Look closely at this particular image. Which answer did most of those volunteers choose? "
            "Reply with the single capital letter of that answer and nothing else.")


def output_name():
    try:
        return next(iter(api.GalaxyVotes.output_fields))
    except Exception:
        return "answer"


def has_target(example, question):
    vals = example.fractions[api.question_slice(question)]
    return all(v is not None for v in vals)


def majority_index(example, question):
    vals = list(example.fractions[api.question_slice(question)])
    return max(range(len(vals)), key=lambda i: vals[i])


def demo_of(example, question):
    return example.copy(**{output_name(): letters_of(question)[majority_index(example, question)]})


def candidates(rest, question, rng):
    """Per majority answer: two clear galaxies and one ambiguous one (from the less clear half)."""
    sl = api.question_slice(question)
    groups = {}
    for e in rest:
        if has_target(e, question):
            groups.setdefault(majority_index(e, question), []).append(e)
    out, seen = [], set()
    for i in sorted(groups):
        ranked = sorted(groups[i], key=lambda e: -max(e.fractions[sl]))
        clear = ranked[:6]
        mixed = ranked[len(ranked) // 2:]
        picks = rng.sample(clear, min(2, len(clear)))
        if mixed:
            picks += rng.sample(mixed, 1)
        for e in picks:
            if e.galaxy_id not in seen:
                seen.add(e.galaxy_id)
                out.append(e)
    rng.shuffle(out)
    return out


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q))) for q in api.QUESTIONS}

    def one(self, lm, question, image):
        letters = letters_of(question)
        with dspy.context(lm=lm):
            probs = api.ask_probabilities(self.ask[question], image, letters, max_tokens=2)
        if not isinstance(probs, dict):
            probs = {}
        return [probs.get(letter) for letter in letters]

    def forward(self, image):
        lm = api.lm()
        questions = list(api.QUESTIONS)
        with ThreadPoolExecutor(max_workers=len(questions)) as ex:
            found = dict(zip(questions, ex.map(lambda q: self.one(lm, q, image), questions)))
        return api.result(api.clip(api.normalise(api.values(found))))


def question_score(program, lm, question, held):
    with ThreadPoolExecutor(max_workers=16) as ex:
        raws = list(ex.map(lambda e: program.one(lm, question, e.image), held))
    errs = [api.galaxy_rmse(e, api.clip(api.normalise(api.values({question: raw})))) ** 2
            for e, raw in zip(held, raws)]
    return sum(errs) / len(errs)


def closeness(gold, pred, trace=None):
    return 1.0 - api.galaxy_rmse(gold, api.values_of(pred))


def projected_seconds(prog, items):
    t0 = time.time()
    dspy.Evaluate(devset=items, metric=closeness, num_threads=16, display_progress=False,
                  display_table=False, max_errors=100000)(prog)
    return (time.time() - t0) * 300.0 / max(len(items), 1)


def optimise(program):
    api.handover(program.deepcopy())
    chosen = {}
    reserve = 120.0
    try:
        pool = api.pool()
        rng = random.Random(0)
        rng.shuffle(pool)
        if len(pool) < 6:
            return program
        n_held = min(80, len(pool) // 2)
        held, rest = pool[:n_held], pool[n_held:]
        lm = api.lm()
        questions = list(api.QUESTIONS)
        for n, q in enumerate(questions):
            if api.time_left() < reserve + 20:
                break
            hq = [e for e in held if has_target(e, q)]
            if len(hq) < 3:
                continue
            slice_end = api.time_left() - (api.time_left() - reserve) / (len(questions) - n)
            program.ask[q].demos = []
            best_demos, best_s, first = [], question_score(program, lm, q, hq), None
            pool_q = candidates(rest, q, rng)
            for e in pool_q:
                if api.time_left() < max(reserve, slice_end):
                    break
                demos = [demo_of(e, q)]
                program.ask[q].demos = demos
                s = question_score(program, lm, q, hq)
                if s < best_s:
                    best_s, best_demos, first = s, demos, e
            if first is not None:
                first_class = majority_index(first, q)
                seen, seconds = set(), []
                for e in pool_q:
                    c = majority_index(e, q)
                    if c != first_class and c not in seen:
                        seen.add(c)
                        seconds.append(e)
                for e in seconds[:4]:
                    if api.time_left() < max(reserve, slice_end):
                        break
                    demos = [best_demos[0], demo_of(e, q)]
                    program.ask[q].demos = demos
                    s = question_score(program, lm, q, hq)
                    if s < best_s:
                        best_s, best_demos = s, demos
            chosen[q] = best_demos
            program.ask[q].demos = best_demos
            api.handover(program.deepcopy())

        for q in api.QUESTIONS:
            program.ask[q].demos = chosen.get(q, [])
        if api.time_left() > 80 and any(len(d) > 1 for d in chosen.values()):
            if projected_seconds(program, held[:32]) > 850:
                chosen = {q: d[:1] for q, d in chosen.items()}
    except Exception:
        pass
    for q in api.QUESTIONS:
        program.ask[q].demos = chosen.get(q, [])
    api.handover(program)
    return program
