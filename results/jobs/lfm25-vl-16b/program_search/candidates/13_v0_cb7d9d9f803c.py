"""Two readouts per galaxy, combined by a plain mean for each question.

(1) The stored ten-line call of the earlier prompt stage. It is read with the standard parser and each question
    is divided by its sum.
(2) One short multiple-choice call per question in each of two answer orders (as listed, and reversed). The
    probabilities of the answer letters are mapped back to the answers and divided by their sum. The plain mean
    over the two orders is taken.

For each question the program takes the plain mean of (1) and (2), divides by the sum and clips. The letter calls
vary from galaxy to galaxy but are peaked and biased. The ten-line call is steady. The optimisation step picks
labelled pool galaxies as examples for the ten-line call only (zero, one or two, with their true percentages in
the ten-line format), and scores each choice by the error of the whole mean on held-out pool galaxies. The letter
readout of those galaxies does not depend on the examples, so it is computed once. Every improvement is handed
over."""

import random
import string
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Plain mean of two readouts per question: the stored ten-line call (labelled pool examples chosen by timed search on the whole mean) and letter probabilities in forward and reversed answer order."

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


def order_of(question, reverse):
    answers = list(api.QUESTIONS[question])
    return answers[::-1] if reverse else answers


def letter_instruction(question, reverse):
    order = order_of(question, reverse)
    lines = "\n".join(f"{LETTERS[i]}) {b} ({describe(question, b)})" for i, b in enumerate(order))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{HINTS.get(question, question)} {context_of(question)}\nThe possible answers were:\n{lines}\n"
            "Look closely at this particular image. Which answer did most of those volunteers choose? "
            "Reply with the single capital letter of that answer and nothing else.")


def key_of(question, reverse):
    return question + ("|rev" if reverse else "|fwd")


JOBS = [(q, rev) for q in api.QUESTIONS for rev in (False, True)]


def letters_by_question(got):
    per_q = {}
    for (q, rev), vals in zip(JOBS, got):
        per_q.setdefault(q, []).append(list(vals))
    return {q: api.mean(lists) for q, lists in per_q.items()}


def combine(line_vals, letter_vals):
    found = {}
    for q in api.QUESTIONS:
        sl = api.question_slice(q)
        parts = [list(line_vals[sl])]
        if q in letter_vals:
            parts.append(list(letter_vals[q]))
        found[q] = api.mean(parts)
    return api.clip(api.normalise(api.values(found)))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.lines = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))
        self.ask = {key_of(q, rev): dspy.Predict(api.GalaxyVotes.with_instructions(letter_instruction(q, rev)))
                    for q, rev in JOBS}

    def letter_job(self, lm, job, image):
        q, rev = job
        order = order_of(q, rev)
        letters = list(LETTERS[:len(order)])
        with dspy.context(lm=lm):
            probs = api.ask_probabilities(self.ask[key_of(q, rev)], image, letters, max_tokens=2)
        if not isinstance(probs, dict):
            probs = {}
        by_answer = {b: probs.get(letter) for letter, b in zip(letters, order)}
        raw = [by_answer[b] for b in api.QUESTIONS[q]]
        return list(api.normalise(api.values({q: raw}))[api.question_slice(q)])

    def line_job(self, lm, image):
        with dspy.context(lm=lm):
            reply = api.ask(self.lines, image)
        return api.normalise(api.parse(reply if isinstance(reply, str) else ""))

    def letter_values(self, lm, image):
        return letters_by_question([self.letter_job(lm, job, image) for job in JOBS])

    def forward(self, image):
        lm = api.lm()
        with ThreadPoolExecutor(max_workers=8) as ex:
            line_future = ex.submit(self.line_job, lm, image)
            got = list(ex.map(lambda job: self.letter_job(lm, job, image), JOBS))
            line_vals = line_future.result()
        return api.result(combine(line_vals, letters_by_question(got)))


def optimise(program):
    api.handover(program)
    best = program
    try:
        pool = api.pool()
        rng = random.Random(0)
        rng.shuffle(pool)
        if len(pool) < 6:
            return best
        n_held = min(56, len(pool) // 2)
        held, rest = pool[:n_held], pool[n_held:]
        full = [e for e in rest if all(v is not None for v in e.fractions)] or rest
        lm = api.lm()

        with ThreadPoolExecutor(max_workers=16) as ex:
            cache = list(ex.map(lambda e: program.letter_values(lm, e.image), held))

        def score(cand):
            with ThreadPoolExecutor(max_workers=16) as ex:
                lines = list(ex.map(lambda e: cand.line_job(lm, e.image), held))
            errs = [api.galaxy_rmse(e, combine(l, c)) ** 2 for e, l, c in zip(held, lines, cache)]
            return sum(errs) / len(errs)

        t0 = time.time()
        best_score = score(program)
        per_eval = time.time() - t0 + 5.0

        trial = 0
        while api.time_left() > 1.5 * per_eval + 20:
            k = 1 if trial % 3 == 0 else 2
            trial += 1
            chosen = rng.sample(full, min(k, len(full)))
            cand = program.deepcopy()
            cand.lines.demos = list(chosen)
            t1 = time.time()
            s = score(cand)
            per_eval = max(per_eval, time.time() - t1 + 5.0)
            if s < best_score:
                best_score, best = s, cand
                api.handover(best)
    except Exception:
        pass
    api.handover(best)
    return best
