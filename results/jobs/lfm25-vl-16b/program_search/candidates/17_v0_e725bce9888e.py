"""Two readouts per galaxy, combined by a plain mean for each question.

(1) One short multiple-choice call per question (ten calls). The probabilities of the answer letters are read as
    the answers' values, divided by their sum.
(2) The stored ten-line call of the earlier prompt stage, read with the standard parser, each question divided by
    its sum.

For each question the program takes the plain mean of (1) and (2), divides by the sum and clips. The letter
readout varies with the galaxy but is peaked. The ten-line readout is steady but nearly constant. Their mean keeps
the letter readout's signal and pulls it toward realistic shares.

The optimisation step learns examples for both readouts, each scored on the error of the mean on held-out pool
galaxies. First comes a coordinate search per question: at most one labelled pool galaxy per letter predictor,
whose answer is the letter of its majority answer. Then a random search over one or two labelled pool galaxies
for the ten-line call. Every improvement is handed over. Last, the chosen program is timed on held-out galaxies.
If scoring the 300 would run long, the ten-line examples are dropped; if it would run very long, the letter
examples are dropped too."""

import random
import string
import time
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Plain mean per question of letter probabilities (one labelled example per question, coordinate search) and the stored ten-line call (one or two labelled examples, random search), both chosen on the mean's held-out error."

LETTERS = string.ascii_uppercase

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk, does it show features "
                          "or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the galaxy (a ring, lens, dust lane, irregular shape, "
                     "merger or disturbance)?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "bulge-shape": "Does the edge-on galaxy have a bulge at its centre, and if so what shape is it?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}

DESC = {
    "smooth-or-featured": {"smooth": "smooth and rounded, no sign of a disk or features",
                           "featured-or-disk": "shows features or a disk",
                           "artifact": "a star or an image artifact, not a galaxy"},
    "disk-edge-on": {"yes": "a disk seen exactly edge-on", "no": "not edge-on"},
    "has-spiral-arms": {"yes": "spiral arms are visible", "no": "no spiral arms"},
    "bar": {"yes": "a bar through the centre", "no": "no bar"},
    "bulge-size": {"no": "no bulge", "no-bulge": "no bulge", "just-noticeable": "a just noticeable bulge",
                   "obvious": "an obvious bulge", "dominant": "a dominant bulge"},
    "something-odd": {"yes": "something odd is present", "no": "nothing odd"},
    "how-rounded": {"round": "completely round", "completely-round": "completely round",
                    "in-between": "in between round and cigar-shaped", "cigar-shaped": "cigar-shaped, long and thin"},
    "bulge-shape": {"round": "a rounded bulge", "rounded": "a rounded bulge", "boxy": "a boxy bulge",
                    "no-bulge": "no bulge", "none": "no bulge"},
    "spiral-winding": {"tight": "tightly wound arms", "medium": "medium wound arms", "loose": "loosely wound arms"},
    "spiral-arm-count": {"1": "one arm", "2": "two arms", "3": "three arms", "4": "four arms",
                         "more-than-4": "more than four arms", "cant-tell": "the number of arms cannot be told"},
}


def describe(question, answer):
    return DESC.get(question, {}).get(answer, answer)


def context_of(question):
    parents = [(q, a) for (q, a), follow in api.FOLLOW_UP.items() if question in follow]
    if not parents:
        return "Every volunteer was asked this question."
    said = " or ".join(f"'{describe(q, a)}' to the question '{q}'" for q, a in parents)
    return f"This question was asked only of volunteers who had answered {said}."


def letters_of(question):
    return list(LETTERS[:len(api.QUESTIONS[question])])


def letter_instruction(question):
    lines = "\n".join(f"{letter}) {b} ({describe(question, b)})"
                      for letter, b in zip(letters_of(question), api.QUESTIONS[question]))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"{HINTS.get(question, question)} {context_of(question)}\nThe possible answers were:\n{lines}\n"
            "Look closely at this particular image. Which answer did most of those volunteers choose? "
            "Reply with the single capital letter of that answer and nothing else.")


def output_name():
    try:
        return next(iter(api.GalaxyVotes.output_fields))
    except Exception:
        return "answer"


def has_target(example, question):
    vals = example.fractions[api.question_slice(question)]
    return all(v is not None for v in vals)


def majority_index(example, question):
    vals = list(example.fractions[api.question_slice(question)])
    return max(range(len(vals)), key=lambda i: vals[i])


def letter_demo(example, question):
    return example.copy(**{output_name(): letters_of(question)[majority_index(example, question)]})


def line_demo(example):
    return example.copy(**{output_name(): example.answer})


def candidates(rest, question, rng):
    sl = api.question_slice(question)
    groups = {}
    for e in rest:
        if has_target(e, question):
            groups.setdefault(majority_index(e, question), []).append(e)
    out = []
    for i in sorted(groups):
        clear = sorted(groups[i], key=lambda e: -max(e.fractions[sl]))[:6]
        out += rng.sample(clear, min(2, len(clear)))
    rng.shuffle(out)
    return out


def mean_of(line_vals, letter_q, question):
    sl = api.question_slice(question)
    parts = [list(line_vals[sl])]
    if letter_q is not None:
        parts.append(list(letter_q))
    return api.mean(parts)


def combine(line_vals, letter_vals):
    found = {q: mean_of(line_vals, letter_vals.get(q), q) for q in api.QUESTIONS}
    return api.clip(api.normalise(api.values(found)))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.lines = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(letter_instruction(q)))
                    for q in api.QUESTIONS}

    def letter_job(self, lm, question, image):
        letters = letters_of(question)
        with dspy.context(lm=lm):
            probs = api.ask_probabilities(self.ask[question], image, letters, max_tokens=2)
        if not isinstance(probs, dict):
            probs = {}
        raw = [probs.get(letter) for letter in letters]
        return list(api.normalise(api.values({question: raw}))[api.question_slice(question)])

    def line_job(self, lm, image):
        with dspy.context(lm=lm):
            reply = api.ask(self.lines, image)
        return api.normalise(api.parse(reply if isinstance(reply, str) else ""))

    def forward(self, image):
        lm = api.lm()
        questions = list(api.QUESTIONS)
        with ThreadPoolExecutor(max_workers=len(questions) + 1) as ex:
            line_future = ex.submit(self.line_job, lm, image)
            got = list(ex.map(lambda q: self.letter_job(lm, q, image), questions))
            line_vals = line_future.result()
        return api.result(combine(line_vals, dict(zip(questions, got))))


def closeness(gold, pred, trace=None):
    return 1.0 - api.galaxy_rmse(gold, api.values_of(pred))


def projected_seconds(prog, items):
    t0 = time.time()
    dspy.Evaluate(devset=items, metric=closeness, num_threads=16, display_progress=False,
                  display_table=False, max_errors=100000)(prog)
    return (time.time() - t0) * 300.0 / max(len(items), 1)


def optimise(program):
    api.handover(program.deepcopy())
    letter_chosen = {}
    line_chosen = []
    try:
        pool = api.pool()
        rng = random.Random(0)
        rng.shuffle(pool)
        if len(pool) < 8:
            return program
        n_held = min(48, len(pool) // 2)
        held, rest = pool[:n_held], pool[n_held:]
        lm = api.lm()

        def lines_of(prog):
            with ThreadPoolExecutor(max_workers=16) as ex:
                return list(ex.map(lambda e: prog.line_job(lm, e.image), held))

        def letters_on(question, idx):
            with ThreadPoolExecutor(max_workers=16) as ex:
                return list(ex.map(lambda i: program.letter_job(lm, question, held[i].image), idx))

        lines = lines_of(program)

        def q_score(question, idx, vals):
            errs = [api.galaxy_rmse(held[i], api.clip(api.normalise(api.values(
                {question: mean_of(lines[i], v, question)})))) ** 2 for i, v in zip(idx, vals)]
            return sum(errs) / len(errs)

        # Phase 1: one letter example per question, scored on the mean with the ten-line readout.
        cache = {}
        reserve = 600.0
        questions = list(api.QUESTIONS)
        for n, q in enumerate(questions):
            program.ask[q].demos = []
            idx = [i for i, e in enumerate(held) if has_target(e, q)]
            if len(idx) < 3:
                continue
            if api.time_left() < reserve:
                if api.time_left() > 300:
                    cache[q] = dict(zip(idx, letters_on(q, idx)))
                continue
            slice_end = api.time_left() - (api.time_left() - reserve) / (len(questions) - n)
            best_vals = letters_on(q, idx)
            best_s, best_demos = q_score(q, idx, best_vals), []
            for e in candidates(rest, q, rng):
                if api.time_left() < max(reserve, slice_end):
                    break
                demos = [letter_demo(e, q)]
                program.ask[q].demos = demos
                vals = letters_on(q, idx)
                s = q_score(q, idx, vals)
                if s < best_s:
                    best_s, best_demos, best_vals = s, demos, vals
            letter_chosen[q] = best_demos
            program.ask[q].demos = best_demos
            cache[q] = dict(zip(idx, best_vals))
            api.handover(program.deepcopy())

        # Phase 2: labelled examples for the ten-line call, scored on the whole mean.
        def full_score(line_list):
            errs = []
            for i, lv in enumerate(line_list):
                letter_i = {q: cache[q][i] for q in cache if i in cache[q]}
                errs.append(api.galaxy_rmse(held[i], combine(lv, letter_i)) ** 2)
            return sum(errs) / len(errs)

        full = [e for e in rest if all(v is not None for v in e.fractions)]
        if len(full) < 4:
            full = rest
        first = api.question_slice(api.FIRST_QUESTION)

        def leaning(e, smooth):
            f = e.fractions[first]
            if f[0] is None or f[1] is None:
                return False
            return f[0] >= f[1] if smooth else f[1] > f[0]

        smooth_side = [e for e in full if leaning(e, True)] or full
        featured_side = [e for e in full if leaning(e, False)] or full

        t0 = time.time()
        best_score = full_score(lines)
        per_eval = time.time() - t0 + 30.0
        trial = 0
        while api.time_left() > 1.5 * per_eval + 130:
            if trial % 3 == 0:
                chosen = [rng.choice(full)]
            else:
                chosen = [rng.choice(smooth_side), rng.choice(featured_side)]
                rng.shuffle(chosen)
                if chosen[0].galaxy_id == chosen[1].galaxy_id:
                    chosen = chosen[:1]
            trial += 1
            cand = program.deepcopy()
            cand.lines.demos = [line_demo(e) for e in chosen]
            t1 = time.time()
            s = full_score(lines_of(cand))
            per_eval = max(per_eval, time.time() - t1)
            if s < best_score:
                best_score, line_chosen = s, [line_demo(e) for e in chosen]
                program.lines.demos = line_chosen
                api.handover(program.deepcopy())

        # Timing check: scoring the 300 must stay well inside its limit.
        program.lines.demos = line_chosen
        for q in api.QUESTIONS:
            program.ask[q].demos = letter_chosen.get(q, [])
        if api.time_left() > 100 and (line_chosen or any(letter_chosen.values())):
            p = projected_seconds(program, held[:32])
            if p > 850:
                line_chosen = []
            if p > 1100:
                letter_chosen = {}
    except Exception:
        pass
    program.lines.demos = line_chosen
    for q in api.QUESTIONS:
        program.ask[q].demos = letter_chosen.get(q, [])
    api.handover(program)
    return program
