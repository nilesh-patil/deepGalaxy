"""The stored single-call prompt of the earlier stage, with labelled examples placed before the question: pool
galaxies with their vote fractions written out in the ten-line format, so the small model sees what typical
answers look like next to their images. Example sets are drawn by dspy.LabeledFewShot in repeated rounds with
different shuffles and sizes; each is scored with api.metric on a held-out slice of the pool, and the best so far
is handed over after every round."""

import random
import time

import dspy

from search import program_api as api

IDEA = ("Stored single-call prompt plus 1-3 labelled pool galaxies as examples, chosen by repeated "
        "LabeledFewShot rounds scored on a pool slice; best handed over each round.")


def output_name():
    return list(api.GalaxyVotes.output_fields.keys())[0]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.parse(api.ask(self.predict, image))))


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def optimise(program):
    pool = api.pool()
    out = output_name()
    examples = []
    for ex in pool:
        if ex.get("answer"):
            examples.append(ex.copy(**{out: ex.answer}).with_inputs("image"))
    rng = random.Random(0)
    rng.shuffle(examples)
    n_dev = min(40, max(4, len(examples) // 3))
    devset, trainset = examples[:n_dev], examples[n_dev:]

    start = time.time()
    best, best_score = program, score(program, devset)
    api.handover(best)
    round_time = max(time.time() - start, 1.0)

    k_choices = [1, 2, 3]
    r = 0
    while api.time_left() > 2.5 * round_time + 20 and trainset:
        r += 1
        t0 = time.time()
        sample = list(trainset)
        random.Random(r).shuffle(sample)
        k = k_choices[r % len(k_choices)]
        candidate = dspy.LabeledFewShot(k=k).compile(program.deepcopy(), trainset=sample[:max(k * 8, k)])
        s = score(candidate, devset)
        if s > best_score:
            best, best_score = candidate, s
            api.handover(best)
        round_time = max(round_time, time.time() - t0)
    api.handover(best)
    return best
