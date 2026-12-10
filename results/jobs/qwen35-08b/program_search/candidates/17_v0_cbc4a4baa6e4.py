"""Two kinds of call per galaxy, combined by a plain mean of calls.

(1) One greedy call with the stored stage-d prompt: all 30 values in the ten-line format, read with the
standard parser and normalised per question.
(2) One short yes/no call per answer for the questions at the top of the tree (at most sixteen answers),
read as the expected value over the yes/no answer tokens and normalised per question.

The optimisation step gives the yes/no predictors of the first questions two labelled image examples each:
one pool galaxy where volunteers clearly chose that answer (assistant turn "yes") and one where they clearly
did not ("no"). dspy.LabeledFewShot places each draw. A few draws and the zero-shot combined program are
scored with api.metric on held-out pool galaxies, and the best is handed over. Where both calls give a value
the program takes their plain mean, then normalises per question and clips. Unread places stay empty."""

import random

import dspy

from search import program_api as api

IDEA = "Plain mean of stored-prompt full reply and per-answer yes/no token probabilities (~16 answers), yes/no predictors given clear-yes/clear-no labelled image examples by LabeledFewShot, kept only if better on pool."

MAX_ANSWER_CALLS = 16
YES_NO = {"yes": 1, "Yes": 1, "no": 0, "No": 0}
OPTIONS = list(YES_NO)
OUT = next(iter(api.GalaxyVotes.output_fields))
DEMO_QUESTIONS = ("smooth-or-featured", "disk-edge-on", "has-spiral-arms", "how-rounded")
N_DRAWS = 4

QTEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk, or does it have features "
                          "or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge, compared with the rest of the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre? If so, what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "merging": "Is the galaxy merging or disturbed?",
}

AHINT = {
    "smooth-or-featured::smooth": "smooth and rounded, no features",
    "smooth-or-featured::featured-or-disk": "shows features or a disk such as arms, a bar, clumps or an edge-on disk",
    "smooth-or-featured::artifact": "a star or image artifact, not a galaxy",
    "disk-edge-on::yes": "yes, it is a flat disk seen exactly edge-on, a thin streak of light",
    "disk-edge-on::no": "no, it is not seen edge-on",
    "has-spiral-arms::yes": "yes, spiral arms are visible",
    "has-spiral-arms::no": "no, there are no spiral arms",
    "bar::yes": "yes, a straight bar runs through the centre",
    "bar::no": "no, there is no bar",
}


def tree_order():
    order, todo = [], [api.FIRST_QUESTION]
    while todo:
        q = todo.pop(0)
        if q in order or q not in api.QUESTIONS:
            continue
        order.append(q)
        for a in api.QUESTIONS[q]:
            todo += list(api.FOLLOW_UP.get((q, a), ()))
    return order + [q for q in api.QUESTIONS if q not in order]


def chosen_questions():
    out, total = [], 0
    for q in tree_order():
        k = len(api.QUESTIONS[q])
        if total + k > MAX_ANSWER_CALLS:
            continue
        out.append(q)
        total += k
    return out


def key(q, a):
    return q + "::" + a


def instructions(q, a):
    answers = ", ".join(api.QUESTIONS[q])
    hint = AHINT.get(key(q, a))
    label = f"'{a}'" + (f" ({hint})" if hint else "")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "
            f"They were asked: {QTEXT.get(q, q)} The possible answers were: {answers}. "
            f"Looking at this particular galaxy, would a typical volunteer choose the answer {label}? "
            "Reply with yes or no and nothing else.")


def table_of(reply):
    t = reply if isinstance(reply, dict) else {}
    for name in ("probabilities", "probs"):
        if isinstance(t.get(name), dict):
            t = t[name]
    return t


def number(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def expected(reply, scale):
    t = table_of(reply)
    num, den = 0.0, 0.0
    for option, value in scale.items():
        p = number(t.get(option))
        if p is None or p < 0:
            continue
        num += p * value
        den += p
    return num / den if den > 0 else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt()
        if prompt is None:
            prompt = api.SEED_INSTRUCTIONS
        self.full = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))
        self.questions = chosen_questions()
        self.ask = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a)))
                    for q in self.questions for a in api.QUESTIONS[q]}

    def forward(self, image):
        whole = api.normalise(api.parse(api.ask(self.full, image)))
        found = {}
        for q in self.questions:
            found[q] = [expected(api.ask_probabilities(self.ask[key(q, a)], image, OPTIONS, max_tokens=2), YES_NO)
                        for a in api.QUESTIONS[q]]
        per_answer = api.normalise(api.values(found))
        return api.result(api.clip(api.normalise(api.mean([whole, per_answer]))))


class One(dspy.Module):
    def __init__(self, predictor):
        super().__init__()
        self.predict = predictor

    def forward(self, image):
        return self.predict(image=image)


def clear_examples(pool, q, a):
    where = api.question_slice(q)
    idx = list(api.QUESTIONS[q]).index(a)
    yes, no = [], []
    for ex in pool:
        fr = list(ex.fractions)[where]
        if not fr or any(v is None for v in fr):
            continue
        votes = ex.votes if isinstance(ex.votes, dict) else {}
        count = votes.get(q)
        if isinstance(count, (int, float)) and count < 10:
            continue
        v = fr[idx]
        if v >= 0.75:
            yes.append(ex.copy(**{OUT: "yes"}).with_inputs("image"))
        elif v <= 0.1:
            no.append(ex.copy(**{OUT: "no"}).with_inputs("image"))
    return yes, no


def with_demos(program, groups, seed):
    cand = program.deepcopy()
    rng = random.Random(seed)
    for k, (yes, no) in groups.items():
        if k not in cand.ask or not yes or not no:
            continue
        demos = [rng.choice(yes), rng.choice(no)]
        rng.shuffle(demos)
        compiled = dspy.LabeledFewShot(k=2).compile(One(cand.ask[k]), trainset=demos, sample=False)
        cand.ask[k].demos = list(compiled.predict.demos)
    return cand


def works(program, ex):
    try:
        vals = api.values_of(program(image=ex.image))
        return any(v is not None for v in vals)
    except Exception:
        return False


def score_of(result):
    return float(getattr(result, "score", result))


def optimise(program):
    api.handover(program)
    try:
        pool = api.pool()
        random.Random(0).shuffle(pool)
        n_hold = min(16, max(4, len(pool) // 3))
        heldout, source = pool[:n_hold], pool[n_hold:]
        groups = {}
        for q in DEMO_QUESTIONS:
            if q not in program.questions:
                continue
            for a in api.QUESTIONS[q]:
                groups[key(q, a)] = clear_examples(source, q, a)
        if not any(y and n for y, n in groups.values()):
            return program
        evaluate = dspy.Evaluate(devset=heldout, metric=api.metric, num_threads=8, display_progress=False)
        best, best_score = program, score_of(evaluate(program))
        for seed in range(N_DRAWS):
            if api.time_left() < 200:
                break
            cand = with_demos(program, groups, seed)
            if not works(cand, heldout[0]):
                break
            s = score_of(evaluate(cand))
            if s > best_score:
                best, best_score = cand, s
                api.handover(best)
        return best
    except Exception:
        return program
