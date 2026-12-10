# NOTE: the short trial's failure ("failed to run command '~/.pixi/bin/pixi': No such file or
# directory") happened in the harness before this file ran: the pixi binary is missing on the trial machine.
# Nothing in this file caused it, so the program is unchanged. Rerunning will fail the same way until pixi is
# installed or the harness is pointed at the right pixi path.
"""One request per galaxy with a short reply: one numbered line per question, the percentages of its answers in a
fixed order. One example sits before the question. It is a pool galaxy where all ten questions were asked: its
image as a user turn, then its volunteers' percentages written as the short reply in an assistant turn. A
dedicated parser reads the reply, falling back to the standard parser for any line in the named form.
Percentages become fractions, each question is divided by its sum, and values are clipped.

The optimisation step searches over example galaxies, in the manner of dspy.LabeledFewShot with k=1. Each
candidate is scored by its mean api.galaxy_rmse on the same held-out pool galaxies, with its own threaded loop,
so one refused request cannot hide behind an evaluator's error limit. The program is handed over whenever the
score improves, starting from the one with no example. If two candidates in a row fail outright (the endpoint
refuses requests with two images), the search stops and the no-example program stands.

Why: every earlier program collapsed to a constant, and that constant sat far from how volunteers split. A
small model shown one real reply next to its image copies that reply's levels and format. The search picks the
example whose levels carry over best, and the model has a second image to compare against. The short reply
keeps two images per request inside the scoring time."""

import random
import re
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = ("Short numbered-line reply plus one labelled pool galaxy (image + true percentages in that form) chosen by "
        "search on held-out pool galaxies; falls back to no example if two-image requests fail.")

ORDER = tuple(api.QUESTIONS)
LINE = re.compile(r"^\s*[*#]*\s*(?:[Qq](?:uestion)?\s*)?(\d+)\s*[:.)\-]\s*(.*)$")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
IN = next(iter(api.GalaxyVotes.input_fields))
OUT = next(iter(api.GalaxyVotes.output_fields))

BASE = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as Galaxy Zoo volunteers saw it: small "
        "and a little blurry, centred in the frame. Volunteers answered a tree of questions about it. The first "
        "question was asked of everyone, and each later question only of the volunteers whose earlier answers led "
        "to it. For every question below, estimate what percentage of the volunteers who were asked it chose each "
        "answer. Give a split for every question, even one that only a few volunteers would reach. Volunteers often "
        "disagree when a feature is faint, small or ambiguous, so the percentages are rarely exactly 0, 50 or 100.")


def rows():
    return "\n".join(str(i) + ". " + q + " - answers in this order: " + ", ".join(api.QUESTIONS[q])
                     for i, q in enumerate(ORDER, 1))


def tail():
    first = " ".join("N" for a in api.QUESTIONS[ORDER[0]])
    return ("Reply with exactly " + str(len(ORDER)) + " lines and nothing else. Line n starts with the question "
            "number n and a colon, then the percentages of that question's answers in the order listed, whole "
            "numbers separated by single spaces, adding up to 100. The first line has the form: 1: " + first)


INSTRUCTION = BASE + "\n\nThe questions:\n" + rows() + "\n\n" + tail()


def read_compact(text):
    found = {}
    for line in str(text or "").splitlines():
        m = LINE.match(line)
        if not m:
            continue
        i = int(m.group(1))
        if not 1 <= i <= len(ORDER):
            continue
        q = ORDER[i - 1]
        if q in found:
            continue
        rest = m.group(2)
        k = len(api.QUESTIONS[q])
        if "=" in rest:
            vals = api.parse_question(rest, q)
            if all(v is not None for v in vals):
                found[q] = vals
            continue
        nums = NUMBER.findall(rest)
        if len(nums) == k:
            found[q] = [float(n) / 100.0 for n in nums]
    return found


def read(text):
    found = read_compact(text)
    vals = list(api.values(found))
    if len(found) < len(ORDER):
        ten = list(api.parse(text))
        for q in ORDER:
            if q not in found:
                s = api.question_slice(q)
                vals[s] = ten[s]
    return api.clip(api.normalise(vals))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTION))

    def forward(self, image):
        return api.result(read(api.ask(self.predict, image)))


def fractions_of(example):
    try:
        fr = example.fractions
    except (AttributeError, KeyError):
        return None
    return fr if isinstance(fr, (list, tuple)) else None


def complete(example):
    fr = fractions_of(example)
    return fr is not None and all(v is not None for v in fr)


def written(example):
    fr = list(fractions_of(example) or [])
    lines = []
    for i, q in enumerate(ORDER, 1):
        vals = fr[api.question_slice(q)]
        if not vals or any(v is None for v in vals):
            continue
        lines.append(str(i) + ": " + " ".join(str(int(round(100 * v))) for v in vals))
    return "\n".join(lines)


def demo_of(example):
    fields = {IN: example.image, OUT: written(example), "galaxy_id": example.galaxy_id}
    return dspy.Example(**fields).with_inputs(IN)


def with_demo(program, example):
    cand = program.deepcopy()
    cand.predict.demos = [demo_of(example)]
    return cand


def held_rmse(program, held):
    def one(ex):
        try:
            return api.galaxy_rmse(ex, api.values_of(program(image=ex.image)))
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=16) as ex:
        scores = list(ex.map(one, held))
    if not scores or any(s is None for s in scores):
        return None
    return sum(scores) / len(scores)


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(11).shuffle(pool)
    n_held = min(32, max(4, len(pool) // 3))
    held, rest = pool[:n_held], pool[n_held:]
    candidates = [ex for ex in rest if complete(ex)] or rest
    if not candidates or not held:
        return program
    base = held_rmse(program, held)
    best = program
    best_score = base if base is not None else float("inf")
    failures = 0
    for ex in candidates:
        if api.time_left() < 150:
            break
        try:
            cand = with_demo(program, ex)
        except Exception:
            continue
        s = held_rmse(cand, held)
        if s is None:
            failures += 1
            if failures >= 2:
                break
            continue
        failures = 0
        if s < best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
