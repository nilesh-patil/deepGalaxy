"""One request per galaxy in the ten-line format, starting from the stored prompt. dspy.GEPA rewrites the
instruction from api.metric's feedback. During the optimisation step every call is greedy, which is fast. The
program that is handed over reads three replies of the same request: the greedy reply and two sampled replies
(the harness's seeds). Each reply is parsed with the standard parser, the parsed values are averaged place by
place over the replies that gave a value, each question is divided by its sum, and the result is clipped.
Averaging is meant to smooth the small model's erratic numbers and fill places that a single reply leaves
unread."""

import random
import time

import dspy

from search import program_api as api

IDEA = ("Single call; GEPA rewrites the stored instruction (greedy while optimising); the program scores the plain "
        "mean of one greedy and two sampled replies, divided by each question's sum.")

N_SAMPLED = 2


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))
        self.extra = N_SAMPLED

    def forward(self, image):
        replies = [api.parse(api.ask(self.predict, image))]
        if self.extra > 0:
            for text in api.ask_samples(self.predict, image, n=self.extra):
                replies.append(api.parse(text))
        vals = api.mean(replies)
        return api.result(api.clip(api.normalise(vals)))


def with_extra(program, n):
    p = program.deepcopy()
    p.extra = n
    return p


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(1).shuffle(pool)
    n_val = min(24, max(4, len(pool) // 4))
    valset, trainset = pool[:n_val], pool[n_val:n_val + 200]

    best = with_extra(program, 0)
    t0 = time.time()
    best_score = score(best, valset)
    per_call = max((time.time() - t0) / max(len(valset), 1), 0.05)
    api.handover(with_extra(best, N_SAMPLED))

    r = 0
    while api.time_left() > 90 and trainset:
        r += 1
        budget_s = min(api.time_left() - 60, 400.0)
        calls = int(budget_s / (per_call * 2.5))
        if calls < 2 * len(valset) + 10:
            break
        t_round = time.time()
        try:
            gepa = dspy.GEPA(metric=api.metric, max_metric_calls=calls, reflection_lm=api.proposer_lm(),
                             reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=r)
            candidate = gepa.compile(with_extra(best, 0), trainset=trainset, valset=valset)
            candidate = with_extra(candidate, 0)
        except Exception:
            break
        s = score(candidate, valset)
        if s > best_score:
            best, best_score = candidate, s
            api.handover(with_extra(best, N_SAMPLED))
        per_call = max(per_call, (time.time() - t_round) / max(calls, 1))
    final = with_extra(best, N_SAMPLED)
    api.handover(final)
    return final
