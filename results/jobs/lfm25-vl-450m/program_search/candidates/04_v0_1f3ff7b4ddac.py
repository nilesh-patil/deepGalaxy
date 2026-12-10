"""Single call per galaxy; the instruction text is evolved by GEPA from the stored prompt.

GEPA uses the proposer as its reflection model and api.metric's feedback (the worst questions, unread values).
It runs in rounds: the first is small, and each later round's metric-call budget comes from the measured speed
of the previous one and the time left. The best program is handed over after every round. Each question's values
are divided by their sum. If GEPA fails, the program handed over first (the stored prompt) stays the candidate.
"""

import random
import time

import dspy

from search import program_api as api

IDEA = "Stored-prompt single call whose instruction text GEPA rewrites from metric feedback, in time-sized rounds with a handover after each."


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def optimise(program):
    api.handover(program)
    best = program
    try:
        pool = api.pool()
        random.Random(0).shuffle(pool)
        n = len(pool)
        nval = min(24, max(3, n // 3))
        val = pool[:nval]
        train = pool[nval:nval + 80]
        if not train:
            return best
        calls = nval + 24
        rnd = 0
        while calls >= nval + 12:
            t0 = time.time()
            gepa = dspy.GEPA(metric=api.metric, reflection_lm=api.proposer_lm(), max_metric_calls=calls,
                             num_threads=16, reflection_minibatch_size=3, track_stats=False, seed=rnd)
            best = gepa.compile(best, trainset=train, valset=val)
            api.handover(best)
            spent = max(time.time() - t0, 1.0)
            rnd += 1
            left = api.time_left()
            if left < spent * 0.5 + 30:
                break
            rate = calls / spent
            calls = int(min(400, rate * (left - 30) * 0.6))
    except Exception:
        pass
    return best
