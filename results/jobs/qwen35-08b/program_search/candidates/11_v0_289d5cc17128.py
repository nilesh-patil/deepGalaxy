"""The stored stage-d prompt in one call per galaxy, preceded by three labelled examples. Each is a pool
galaxy with its true vote fractions written out as whole percentages in the ten-line format: one mostly
smooth, one featured face-on, one edge-on disk, so the examples span the main kinds of reply.
dspy.LabeledFewShot places a draw. Several random draws and the zero-shot program are scored with api.metric
on held-out pool galaxies; whenever a draw beats the best so far it is handed over. The zero-shot program is
handed over first, and a request with example images that is refused ends the search. Standard parser,
clipped; unread places stay empty."""

import random
from collections import defaultdict

import dspy

from search import program_api as api

IDEA = "Stored prompt, one call, with three labelled pool examples (smooth / featured / edge-on, true percentages) drawn by LabeledFewShot and kept only if they beat zero-shot on held-out pool."

OUT = next(iter(api.GalaxyVotes.output_fields))
N_DRAWS = 6


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt()
        if prompt is None:
            prompt = api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.parse(api.ask(self.predict, image))))


def top_answer(fractions, question):
    vals = list(fractions)[api.question_slice(question)]
    if not vals or any(v is None for v in vals):
        return None
    names = api.QUESTIONS[question]
    return names[max(range(len(vals)), key=lambda i: vals[i])]


def category(ex):
    first = top_answer(ex.fractions, api.FIRST_QUESTION)
    if first is None or first == "artifact":
        return None
    if first == "featured-or-disk" and "disk-edge-on" in api.QUESTIONS:
        if top_answer(ex.fractions, "disk-edge-on") == "yes":
            return "edge-on"
    return first


def number(result):
    return float(getattr(result, "score", result))


def works(program, ex):
    try:
        vals = api.values_of(program(image=ex.image))
        return any(v is not None for v in vals)
    except Exception:
        return False


def optimise(program):
    api.handover(program)
    try:
        pool = api.pool()
        random.Random(0).shuffle(pool)
        n_hold = min(24, max(4, len(pool) // 3))
        heldout, source = pool[:n_hold], pool[n_hold:]
        groups = defaultdict(list)
        for ex in source:
            c = category(ex)
            if c is not None and ex.answer:
                groups[c].append(ex.copy(**{OUT: ex.answer}).with_inputs("image"))
        kinds = sorted(k for k in groups if groups[k])
        if not kinds:
            return program
        evaluate = dspy.Evaluate(devset=heldout, metric=api.metric, num_threads=8, display_progress=False)
        best, best_score = program, number(evaluate(program))
        for seed in range(N_DRAWS):
            if api.time_left() < 200:
                break
            rng = random.Random(seed + 1)
            demos = [rng.choice(groups[k]) for k in kinds][:3]
            rng.shuffle(demos)
            cand = dspy.LabeledFewShot(k=len(demos)).compile(program, trainset=demos, sample=False)
            if not works(cand, heldout[0]):
                break
            score = number(evaluate(cand))
            if score > best_score:
                best, best_score = cand, score
                api.handover(best)
        return best
    except Exception:
        return program
