"""Single call per galaxy (the stored prompt) with labeled pool galaxies placed before the question as examples.

The pool of candidate examples is first narrowed without the model: each complete pool galaxy (all ten questions
asked) is ranked by how well its own vote fractions, taken unchanged as an answer, fit other pool galaxies under the
frozen scorer. The small model tends to copy the numbers of its examples, so examples of typical galaxies anchor its
reply where the scorer is kind. Among the top-ranked galaxies, 1-4 examples are chosen by random search with the
model in the loop, kept only if they beat the current choice on one held-out set and then on two together.
"""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Stored-prompt single call; 1-4 labeled examples drawn from pool galaxies whose own fractions best fit other pool galaxies, then chosen by model-in-the-loop random search."

OUT = next(iter(api.GalaxyVotes.output_fields))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def parallel(fn, items):
    lm = api.lm()

    def run(x):
        with dspy.context(lm=lm):
            return fn(x)

    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(run, items))


def mean_rmse(program, devset):
    errs = parallel(lambda e: api.galaxy_rmse(e, api.values_of(program(image=e.image))), devset)
    return sum(errs) / len(errs)


def complete(e):
    return all(v is not None for v in e.fractions)


def fit_as_answer(example, screen):
    """Mean frozen-scorer RMSE of this pool galaxy's own fractions as the answer for other pool galaxies; used only
    to rank candidate examples."""
    return sum(api.galaxy_rmse(s, list(example.fractions)) for s in screen) / len(screen)


def search(program):
    best = program
    pool = api.pool()
    rng = random.Random(3)
    rng.shuffle(pool)
    n = len(pool)
    ndev = min(32, max(2, n // 4))
    dev1, dev2, rest = pool[:ndev], pool[ndev:2 * ndev], pool[2 * ndev:]
    if not rest:
        return best
    if len(rest) >= 40:
        half = len(rest) // 2
        cands, screen = rest[:half][:400], rest[half:][:150]
    else:
        cands, screen = rest, rest
    full = [e for e in cands if complete(e)] or cands
    ranked = sorted(full, key=lambda e: fit_as_answer(e, screen))[:24]
    demos = [e.copy(**{OUT: e.answer}).with_inputs("image") for e in ranked]
    if not demos:
        return best

    t0 = time.time()
    best1 = mean_rmse(best, dev1)
    best2 = mean_rmse(best, dev2)
    cost = max((time.time() - t0) / 2, 1.0)

    proposals = [demos[:1], demos[:2], demos[:3], demos[1:2], demos[:4], demos[2:3]]
    i = 0
    while True:
        if i < len(proposals):
            chosen = list(proposals[i])
        else:
            k = 1 + (i % 4)
            source = demos[:10] if rng.random() < 0.5 else demos
            chosen = rng.sample(source, min(k, len(source)))
        i += 1
        if i > 10000:
            break
        if not chosen:
            continue
        k = len(chosen)
        if api.time_left() < cost * (1 + k) * 3 + 20:
            break
        cand = Program()
        cand.predict.demos = chosen
        try:
            s1 = mean_rmse(cand, dev1)
            if s1 >= best1:
                continue
            if api.time_left() < cost * (1 + k) * 1.5 + 10:
                break
            s2 = mean_rmse(cand, dev2)
        except Exception:
            continue
        if s1 + s2 < best1 + best2:
            best, best1, best2 = cand, s1, s2
            api.handover(best)
    return best


def optimise(program):
    api.handover(program)
    try:
        return search(program)
    except Exception:
        return None
