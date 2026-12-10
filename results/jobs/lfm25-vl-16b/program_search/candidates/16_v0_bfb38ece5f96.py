"""One short multiple-choice call per question in each of two answer orders (as listed, and reversed). The
probabilities of the answer letters are mapped back to the answers and divided by their sum. The plain mean over
the two orders is taken, then each question's values are divided by their sum and clipped. A letter without a
probability stays without a value.

The optimisation step hands over the program as written. It times a small evaluation and sizes GEPA's
metric-call budget to the time left. GEPA then rewrites the twenty instructions, with the proposer as reflection
model and the per-galaxy metric feedback naming the worst questions. Candidates are selected on a separate
held-out slice of the pool, which also contains the program as written. GEPA's best program is handed over. Any
failure inside GEPA leaves the program as written."""

import random
import string
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Letter-probability multiple choice in forward and reversed answer order (plain mean), GEPA rewriting the twenty instructions with a separate held-out pool slice for selection."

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


def instruction(question, reverse):
    order = order_of(question, reverse)
    lines = "\n".join(f"{LETTERS[i]}) {b} ({describe(question, b)})" for i, b in enumerate(order))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{HINTS.get(question, question)} {context_of(question)}\nThe possible answers were:\n{lines}\n"
            "Look closely at this particular image. Which answer would a volunteer looking at it most likely "
            "choose? Reply with the single capital letter of that answer and nothing else.")


def key_of(question, reverse):
    return question + ("|rev" if reverse else "|fwd")


JOBS = [(q, rev) for q in api.QUESTIONS for rev in (False, True)]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {key_of(q, rev): dspy.Predict(api.GalaxyVotes.with_instructions(instruction(q, rev)))
                    for q, rev in JOBS}
        self.parallel = True

    def one(self, lm, job, image):
        q, rev = job
        order = order_of(q, rev)
        letters = list(LETTERS[:len(order)])
        pred = self.ask[key_of(q, rev)]
        if lm is None:
            probs = api.ask_probabilities(pred, image, letters, max_tokens=2)
        else:
            with dspy.context(lm=lm):
                probs = api.ask_probabilities(pred, image, letters, max_tokens=2)
        if not isinstance(probs, dict):
            probs = {}
        by_answer = {b: probs.get(letter) for letter, b in zip(letters, order)}
        raw = [by_answer[b] for b in api.QUESTIONS[q]]
        return list(api.normalise(api.values({q: raw}))[api.question_slice(q)])

    def forward(self, image):
        if self.parallel:
            lm = api.lm()
            with ThreadPoolExecutor(max_workers=8) as ex:
                got = list(ex.map(lambda job: self.one(lm, job, image), JOBS))
        else:
            got = [self.one(None, job, image) for job in JOBS]
        per_q = {}
        for (q, rev), vals in zip(JOBS, got):
            per_q.setdefault(q, []).append(vals)
        found = {q: api.mean(lists) for q, lists in per_q.items()}
        return api.result(api.clip(api.normalise(api.values(found))))


def closeness(gold, pred, trace=None):
    return 1.0 - api.galaxy_rmse(gold, api.values_of(pred))


def optimise(program):
    api.handover(program)
    try:
        pool = api.pool()
        random.Random(0).shuffle(pool)
        if len(pool) < 8:
            return program
        n_held = min(24, len(pool) // 2)
        held, learn = pool[:n_held], pool[n_held:n_held + 80]

        # GEPA needs the predictor traces, which live in the calling thread: run the calls in sequence.
        program.parallel = False
        probe = held[:min(16, len(held))]
        t0 = time.time()
        dspy.Evaluate(devset=probe, metric=closeness, num_threads=16, display_progress=False,
                      display_table=False, max_errors=100000)(program)
        per_galaxy = max((time.time() - t0) / len(probe), 0.05)

        budget = int(api.time_left() * 0.45 / per_galaxy)
        budget = min(budget, 700)
        if budget < 2 * n_held + 12:
            program.parallel = True
            return program

        gepa = dspy.GEPA(
            metric=api.metric,
            reflection_lm=api.proposer_lm(),
            max_metric_calls=budget,
            reflection_minibatch_size=4,
            candidate_selection_strategy="pareto",
            num_threads=16,
            track_stats=False,
            seed=0,
        )
        best = gepa.compile(program, trainset=learn, valset=held)
        best.parallel = True
        program.parallel = True
        api.handover(best)
        return best
    except Exception:
        program.parallel = True
        api.handover(program)
        return program
