"""One request per galaxy in the ten-line format, starting from the stored prompt. Read with the standard
parser; each question is divided by its sum and the values are clipped. The instruction is optimised by
dspy.MIPROv2 in zero-shot mode: no examples, instruction candidates written by the proposer model
(program-aware and tip-aware, without the dataset summary, which would need the images). Candidates are searched
with minibatch trials scored by api.metric. MIPROv2 runs in short rounds sized from the measured speed, each
starting from the best program so far. Every round's result is rescored on a held-out pool slice and handed over
when it beats the best."""

import random
import time

import dspy

from search import program_api as api

IDEA = ("Single call; MIPROv2 zero-shot instruction proposals and minibatch search in time-boxed rounds on the "
        "pool; best handed over each round.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.parse(api.ask(self.predict, image)))))


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def run_mipro(student, trainset, valset, trials, seed):
    mb = min(16, len(valset))
    compile_kwargs = dict(trainset=trainset, valset=valset, num_trials=trials, minibatch=True,
                          minibatch_size=mb, minibatch_full_eval_steps=max(2, trials // 2),
                          program_aware_proposal=True, data_aware_proposal=False, tip_aware_proposal=True,
                          fewshot_aware_proposal=False)
    for extra in (dict(requires_permission_to_run=False), {}):
        try:
            opt = dspy.MIPROv2(metric=api.metric, prompt_model=api.proposer_lm(), task_model=api.lm(), auto=None,
                               num_candidates=4, max_bootstrapped_demos=0, max_labeled_demos=0, num_threads=16,
                               init_temperature=1.0, seed=seed)
            return opt.compile(student.deepcopy(), **compile_kwargs, **extra)
        except TypeError:
            continue
        except Exception:
            return None
    return None


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(2).shuffle(pool)
    n_val = min(32, max(4, len(pool) // 4))
    valset, trainset = pool[:n_val], pool[n_val:n_val + 300]
    if not trainset:
        trainset = list(valset)

    t0 = time.time()
    best_score = score(program, valset)
    t_eval = max(time.time() - t0, 1.0)
    best = program
    api.handover(best)

    r = 0
    while api.time_left() > 4 * t_eval + 120:
        r += 1
        spare = api.time_left() - 3 * t_eval - 90
        trials = max(3, min(10, int(spare / max(t_eval * 0.8, 1.0))))
        candidate = run_mipro(best, trainset, valset, trials, seed=r)
        if candidate is None:
            break
        if api.time_left() < t_eval + 10:
            break
        try:
            s = score(candidate, valset)
        except Exception:
            break
        if s > best_score:
            best, best_score = candidate, s
            api.handover(best)
    api.handover(best)
    return best
