"""One short multiple-choice call per question (all ten). The probability of each answer's letter is read as that
answer's value. Each question's values are divided by their sum and clipped. A letter without a probability stays
without a value.

The optimisation step chooses examples one question at a time. A question's predictor may hold one labelled pool
galaxy: its image, then the letter of the answer most of its volunteers chose. The search starts from no example
and tries pool galaxies of every majority answer, preferring clear cases. Each choice is scored by that question's
error on held-out pool galaxies. The best choice is kept, and the program is handed over after each question.
The examples show the small model what each answer looks like and shift its bias toward the answers volunteers
actually give."""

import random
import string
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Ten letter-probability calls per galaxy; each question's predictor holds at most one labelled pool galaxy (its majority answer's letter), chosen per question by coordinate search on held-out pool galaxies."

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
    sl = api.question_slice(question)
    groups = {}
    for e in rest:
        if has_target(e, question):
            groups.setdefault(majority_index(e, question), []).append(e)
    out = []
    for i in sorted(groups):
        clear = sorted(groups[i], key=lambda e: -max(e.fractions[sl]))[:6]
        out += rng.sample(clear, min(2, len(clear)))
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


def optimise(program):
    api.handover(program.deepcopy())
    chosen = {}
    try:
        pool = api.pool()
        rng = random.Random(0)
        rng.shuffle(pool)
        if len(pool) < 6:
            return program
        n_held = min(64, len(pool) // 2)
        held, rest = pool[:n_held], pool[n_held:]
        lm = api.lm()
        for q in api.QUESTIONS:
            if api.time_left() < 45:
                break
            hq = [e for e in held if has_target(e, q)]
            if len(hq) < 3:
                continue
            program.ask[q].demos = []
            best_demos, best_s = [], question_score(program, lm, q, hq)
            for e in candidates(rest, q, rng):
                if api.time_left() < 45:
                    break
                demos = [demo_of(e, q)]
                program.ask[q].demos = demos
                s = question_score(program, lm, q, hq)
                if s < best_s:
                    best_s, best_demos = s, demos
            chosen[q] = best_demos
            program.ask[q].demos = best_demos
            api.handover(program.deepcopy())
    except Exception:
        pass
    for q in api.QUESTIONS:
        program.ask[q].demos = chosen.get(q, [])
    api.handover(program)
    return program
