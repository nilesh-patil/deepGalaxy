"""Two greedy calls per galaxy on the same image: one with the stored prompt of the earlier stage, one with a
second instruction. Each reply is read with the standard parser, and lines it misses are read with a lenient
line parser. The values are the plain mean, place by place, of the two replies over those that gave a value,
then each question is divided by its sum and clipped. Averaging two differently worded guesses softens the
single extreme guesses a small model makes, and a line either reply could read gets a value.

The optimisation step chooses the second call's instruction from three hand-written wordings: the seed
instructions, an explicit ten-line form and a short fill-in form. Each pairing is scored with api.metric on a
pool slice, and the best is handed over. Only the instruction text changes."""

import random
import re
import time

import dspy

from search import program_api as api

IDEA = ("Two greedy calls per galaxy (stored prompt + a second wording chosen on a pool slice), lenient parser, "
        "plain mean of the two replies place by place, per-question normalised.")

FORMAT = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
EXPLICIT = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered "
            "ten questions about its shape. For each question, estimate what percentage of volunteers chose "
            "each answer. Reply with exactly the ten lines below and nothing else, in this order, replacing "
            "every N with a whole number from 0 to 100; the numbers on each line add up to 100.\n" + FORMAT)
FILL_IN = ("Galaxy Zoo volunteers classified this galaxy image. Copy the lines below exactly, only replacing each N "
           "with the percentage of volunteers you think chose that answer (whole numbers; each line adds up to "
           "100). Write nothing else.\n" + FORMAT)


def clean_line(line):
    s = line.lower().replace("_", "-").replace("%", " ").replace("can't", "cant").replace("’", "'")
    s = re.sub(r"[*#`>|]", " ", s).strip()
    s = re.sub(r"^[\s\-•\d\.\)]+(?=[a-z])", "", s)
    for q in api.QUESTIONS:
        spaced = q.replace("-", " ")
        if s.startswith(spaced):
            s = q + s[len(spaced):]
            break
    for q in api.QUESTIONS:
        if s.startswith(q):
            rest = s[len(q):].strip(" :=-\t")
            for a in api.QUESTIONS[q]:
                if "-" in a:
                    rest = rest.replace(a.replace("-", " "), a)
            rest = re.sub(r"\s*[:=]\s*", "=", rest)
            rest = rest.replace(",", " ").replace(";", " ")
            return q, rest
    return None, None


def read(text):
    vals = [api.NO_VALUE] * api.N_VALUES
    if not isinstance(text, str) or not text.strip():
        return vals
    try:
        got = api.parse(text)
        if got and len(got) == api.N_VALUES:
            vals = list(got)
    except Exception:
        pass
    for line in text.splitlines():
        q, rest = clean_line(line)
        if q is None or not rest:
            continue
        sl = api.question_slice(q)
        cur = vals[sl]
        if all(v is not None for v in cur):
            continue
        try:
            new = api.parse_question(rest, q)
        except Exception:
            continue
        vals[sl] = [c if c is not None else n for c, n in zip(cur, new)]
    return vals


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.first = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))
        self.second = dspy.Predict(api.GalaxyVotes.with_instructions(EXPLICIT))

    def forward(self, image):
        replies = []
        for predictor in (self.first, self.second):
            try:
                replies.append(read(api.ask(predictor, image)))
            except Exception:
                continue
        vals = api.mean(replies) if replies else [api.NO_VALUE] * api.N_VALUES
        return api.result(api.clip(api.normalise(vals)))


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(2).shuffle(pool)
    devset = pool[:min(48, max(4, len(pool) // 2))]

    best = program
    t0 = time.time()
    try:
        best_score = score(program, devset)
    except Exception:
        best_score = float("-inf")
    round_time = max(time.time() - t0, 1.0)
    api.handover(best)

    for text in (api.SEED_INSTRUCTIONS, FILL_IN):
        if not text or api.time_left() < 1.5 * round_time + 20:
            break
        cand = program.deepcopy()
        cand.second = dspy.Predict(api.GalaxyVotes.with_instructions(text))
        t1 = time.time()
        try:
            s = score(cand, devset)
        except Exception:
            continue
        round_time = max(round_time, time.time() - t1)
        if s > best_score:
            best, best_score = cand, s
            api.handover(best)
    api.handover(best)
    return best
