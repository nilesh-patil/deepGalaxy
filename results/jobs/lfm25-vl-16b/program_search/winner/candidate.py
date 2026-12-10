"""One request per galaxy: the image, then the ten-line instruction, read with the standard parser; each question's
values are divided by their sum and clipped.

The optimisation step learns instruction choice and examples on 48 held-out pool galaxies. It first compares the
stored optimised instruction with the general seed instruction and keeps the better one. It then builds the example
set greedily, one labelled pool galaxy at a time (image plus its true vote percentages in the ten-line format), up
to three. At each stage it tries candidates and keeps the one that lowers held-out error most; each stage has a
share of the time. Candidates are pool galaxies with every question answered, so the examples show all ten lines.
The more typical galaxies are tried first: those closest, cell by cell, to the pool's average shares. That average
only orders the candidates; the program itself carries no numbers. Every improvement is handed over."""

import random
import time

import dspy

from search import program_api as api

IDEA = "Single ten-line call; stored vs seed instruction, then greedy forward selection of up to three labelled pool examples (typical, fully answered galaxies first) on held-out pool galaxies."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def output_name():
    try:
        return next(iter(api.GalaxyVotes.output_fields))
    except Exception:
        return "answer"


def line_demo(example):
    return example.copy(**{output_name(): example.answer})


def closeness(gold, pred, trace=None):
    return 1.0 - api.galaxy_rmse(gold, api.values_of(pred))


def score_of(prog, held):
    ev = dspy.Evaluate(devset=held, metric=closeness, num_threads=16, display_progress=False,
                       display_table=False, max_errors=100000)
    res = ev(prog)
    return float(getattr(res, "score", res))


def candidate_order(rest, rng):
    """Typical galaxies first (closest to the pool's average shares), interleaved with random ones."""
    n = api.N_VALUES
    sums, counts = [0.0] * n, [0] * n
    for e in rest:
        for i, v in enumerate(e.fractions):
            if v is not None:
                sums[i] += v
                counts[i] += 1
    centre = [s / c if c else None for s, c in zip(sums, counts)]

    def dist(e):
        d = [(v - c) ** 2 for v, c in zip(e.fractions, centre) if v is not None and c is not None]
        return sum(d) / len(d) if d else 1.0

    typical = sorted(rest, key=dist)[:40]
    others = [e for e in rest if e not in typical]
    rng.shuffle(typical)
    rng.shuffle(others)
    out, seen = [], set()
    for a, b in zip(typical, others + [None] * len(typical)):
        for e in (a, a, b):
            if e is not None and e.galaxy_id not in seen:
                seen.add(e.galaxy_id)
                out.append(e)
    return out


def optimise(program):
    api.handover(program)
    best = program
    try:
        pool = api.pool()
        rng = random.Random(0)
        rng.shuffle(pool)
        if len(pool) < 8:
            return best
        n_held = min(48, len(pool) // 2)
        held, rest = pool[:n_held], pool[n_held:]
        full = [e for e in rest if all(v is not None for v in e.fractions)]
        if len(full) < 20:
            full = rest

        t0 = time.time()
        best_score = score_of(program, held)
        per_eval = time.time() - t0 + 10.0

        stored = api.stored_prompt()
        if stored is not None and stored != api.SEED_INSTRUCTIONS and api.time_left() > 4 * per_eval:
            cand = program.deepcopy()
            cand.predict.signature = cand.predict.signature.with_instructions(api.SEED_INSTRUCTIONS)
            s = score_of(cand, held)
            if s > best_score:
                best_score, best = s, cand
                api.handover(best)

        order = iter(candidate_order(full, rng))
        chosen = []
        total = api.time_left()
        stage_ends = [total * 0.55, total * 0.25, 0.0]
        for stage_end in stage_ends:
            stage_best = None
            while api.time_left() > max(stage_end, 0.0) + 1.5 * per_eval + 15:
                e = next(order, None)
                if e is None:
                    break
                demos = [line_demo(x) for x in chosen + [e]]
                cand = best.deepcopy()
                cand.predict.demos = demos
                t1 = time.time()
                s = score_of(cand, held)
                per_eval = max(per_eval, time.time() - t1 + 5.0)
                if s > best_score:
                    best_score, stage_best = s, e
                    api.handover(cand)
            if stage_best is not None:
                chosen.append(stage_best)
                best = best.deepcopy()
                best.predict.demos = [line_demo(x) for x in chosen]
    except Exception:
        pass
    api.handover(best)
    return best
