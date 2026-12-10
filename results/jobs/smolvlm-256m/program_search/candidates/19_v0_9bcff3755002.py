"""One greedy call per galaxy with the stored prompt of the earlier stage, read with the standard parser and then
a lenient line parser. That call leaves about half of the values unread, and each unread value counts as 1/k.
So the program then asks the model again, one question per call, for the questions the reply left unread. These
are taken in the order of the question tree (breadth first from api.FIRST_QUESTION), at most MAX_REPAIR per
galaxy so the 300 stay within the scoring clock. A repair reply fills only the places still empty. Each question
is then divided by its sum and clipped.

The optimisation step chooses between two wordings of the one-question instruction. Each is scored with
api.metric on a pool slice, and a wording whose projected scoring time is too long is not kept. Only instruction
text changes."""

import math
import random
import re
import time

import dspy

from search import program_api as api

IDEA = ("Stored ten-line call, then up to two one-question repair calls (tree order) for questions its reply left "
        "unread; repair wording chosen on a pool slice; lenient parsers, normalised.")

MAX_REPAIR = 2
MAX_PROJECTED_S = 1000.0


def tree_order():
    order, todo = [], [api.FIRST_QUESTION]
    while todo:
        q = todo.pop(0)
        if q in order or q not in api.QUESTIONS:
            continue
        order.append(q)
        for a in api.QUESTIONS[q]:
            todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in order]
    order += [q for q in api.QUESTIONS if q not in order]
    return order


ORDER = tree_order()


def wording_a(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{question}' with the answers {answers}. Estimate what percentage of volunteers chose each answer. "
            "Reply with exactly one line in this format, each N a whole number from 0 to 100, the numbers adding "
            "up to 100, and nothing else:\n" + api.FORMAT_LINES[question])


def wording_b(question):
    return ("Galaxy Zoo volunteers looked at this galaxy image and answered the question "
            f"'{question.replace('-', ' ')}'. Copy the line below, replacing each N with the percentage of "
            "volunteers you think chose that answer. Write only that line.\n" + api.FORMAT_LINES[question])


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


def read_one(text, question):
    k = len(api.QUESTIONS[question])
    vals = [api.NO_VALUE] * k
    if not isinstance(text, str) or not text.strip():
        return vals
    try:
        got = api.parse_question(text, question)
        if got and len(got) == k:
            vals = list(got)
    except Exception:
        pass
    for line in text.splitlines():
        if all(v is not None for v in vals):
            break
        q, rest = clean_line(line)
        if q != question:
            s = line.lower().replace("%", " ")
            s = re.sub(r"[*#`>|]", " ", s)
            for a in api.QUESTIONS[question]:
                if "-" in a:
                    s = s.replace(a.replace("-", " "), a)
            rest = re.sub(r"\s*[:=]\s*", "=", s).replace(",", " ").replace(";", " ")
        try:
            new = api.parse_question(rest, question)
        except Exception:
            continue
        vals = [c if c is not None else n for c, n in zip(vals, new)]
    return vals


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.full = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(wording_a(q))) for q in api.QUESTIONS}

    def forward(self, image):
        try:
            text = api.ask(self.full, image)
        except Exception:
            text = ""
        vals = read(text)
        repaired = 0
        for q in ORDER:
            if repaired >= MAX_REPAIR:
                break
            sl = api.question_slice(q)
            cur = vals[sl]
            if all(v is not None for v in cur):
                continue
            repaired += 1
            try:
                reply = api.ask(self.ask[q], image)
            except Exception:
                continue
            new = read_one(reply, q)
            vals[sl] = [c if c is not None else n for c, n in zip(cur, new)]
        return api.result(api.clip(api.normalise(vals)))


def score(program, devset):
    evaluator = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)
    result = evaluator(program)
    return float(getattr(result, "score", result))


def optimise(program):
    pool = [ex.with_inputs("image") for ex in api.pool()]
    random.Random(9).shuffle(pool)
    devset = pool[:min(48, max(4, len(pool) // 3))]
    waves_dev = max(math.ceil(len(devset) / 16), 1)
    waves_full = math.ceil(300 / 16)

    best = program
    t0 = time.time()
    try:
        best_score = score(program, devset)
    except Exception:
        best_score = float("-inf")
    round_time = max(time.time() - t0, 1.0)
    api.handover(best)

    if api.time_left() < 1.5 * round_time + 20:
        return best
    cand = program.deepcopy()
    cand.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(wording_b(q))) for q in api.QUESTIONS}
    t1 = time.time()
    try:
        s = score(cand, devset)
    except Exception:
        s = float("-inf")
    took = max(time.time() - t1, 1.0)
    if s > best_score and took * waves_full / waves_dev < MAX_PROJECTED_S:
        best, best_score = cand, s
        api.handover(best)
    api.handover(best)
    return best
