"""One call per question, asked only where the tree reaches it, each reply a written percentage line; the ten
per-question instructions are rewritten by GEPA (reflection with the proposer model) on the program pool, with
the seed program handed over first so a timeout still leaves a candidate."""

import collections
import random

import dspy

from search import program_api as api

IDEA = "Tree walk with one percentage call per question; GEPA rewrites each question's instruction on the pool using the metric's per-question feedback."

PARENTS = collections.defaultdict(list)
for (_q, _a), _fs in api.FOLLOW_UP.items():
    for _f in _fs:
        PARENTS[_f].append((_q, _a))


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    text = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers, members of the "
            f"public looking at this same small image, were asked '{question}' with the answers {answers}. ")
    if PARENTS.get(question):
        reached = " or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        text += f"Only volunteers who had answered {reached} were asked this; estimate their answers. "
    text += ("Volunteers often disagree, so the split is rarely all-or-nothing: estimate what percentage of "
             "volunteers chose each answer. Answer with exactly one line in this format, each N a whole number "
             "from 0 to 100, the numbers adding up to 100:\n" + api.FORMAT_LINES[question])
    return text


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = api.parse_question(api.ask(self.ask[q], image), q)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(0).shuffle(pool)
    n_val = min(30, len(pool) // 3)
    valset = pool[:n_val]
    trainset = pool[n_val:n_val + 120]
    budget = 450 if api.time_left() > 900 else 50
    gepa = dspy.GEPA(
        metric=api.metric,
        reflection_lm=api.proposer_lm(),
        max_metric_calls=budget,
        reflection_minibatch_size=4,
        num_threads=16,
        track_stats=False,
    )
    best = gepa.compile(program, trainset=trainset, valset=valset)
    api.handover(best)
    return best
