"""Two kinds of call per galaxy, combined by a plain mean of calls.

(1) One greedy call with the stored stage-d prompt: all 30 values (standard parser, normalised per question).
(2) For each question at the top of the tree (at most twenty answers), one shared yes/no predictor. The
candidate answer arrives as an input field, so each question has a single instruction. There is one call per
answer, read as the expected value over the yes/no answer tokens and normalised per question.

GEPA, with the proposer as reflection model and api.metric's feedback, rewrites the few instructions on the
program pool. The budget is kept small: earlier GEPA runs on many calls per galaxy ran out of time before
handing anything over. The zero-shot program is handed over first. The program takes the plain mean of the
two readings, then normalises per question and clips. Unread places stay empty."""

import random

import dspy

from search import program_api as api

IDEA = "Stored full reply averaged with per-answer yes/no probabilities from one shared predictor per question (answer as input field); GEPA rewrites those few instructions with a budget that finishes in time."

MAX_ANSWER_CALLS = 20
YES_NO = {"yes": 1, "Yes": 1, "no": 0, "No": 0}
OPTIONS = list(YES_NO)
AFIELD = "candidate_answer"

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


def answer_text(q, a):
    hint = AHINT.get(key(q, a))
    return f"'{a}'" + (f" ({hint})" if hint else "")


def question_instructions(q):
    answers = ", ".join(api.QUESTIONS[q])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "
            f"They were asked: {QTEXT.get(q, q)} The possible answers were: {answers}. The candidate_answer line "
            "names one of these answers. Looking at this particular galaxy, would a typical volunteer choose the "
            "candidate answer? Reply with yes or no and nothing else.")


def judge_signature(q):
    sig = api.GalaxyVotes.append(AFIELD, dspy.InputField(desc="one possible answer to the question"), type_=str)
    return sig.with_instructions(question_instructions(q))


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
        self.judge = {q: dspy.Predict(judge_signature(q)) for q in self.questions}

    def forward(self, image):
        whole = api.normalise(api.parse(api.ask(self.full, image)))
        found = {}
        for q in self.questions:
            found[q] = [expected(api.ask_probabilities(self.judge[q], image, OPTIONS, max_tokens=2,
                                                       **{AFIELD: answer_text(q, a)}), YES_NO)
                        for a in api.QUESTIONS[q]]
        per_answer = api.normalise(api.values(found))
        return api.result(api.clip(api.normalise(api.mean([whole, per_answer]))))


def optimise(program):
    api.handover(program)
    try:
        pool = api.pool()
        random.Random(0).shuffle(pool)
        short = api.time_left() < 600
        n_hold = min(8, max(3, len(pool) // 4))
        heldout = pool[:n_hold]
        trainset = pool[n_hold:n_hold + 60]
        optimizer = dspy.GEPA(
            metric=api.metric,
            reflection_lm=api.proposer_lm(),
            max_metric_calls=14 if short else 80,
            reflection_minibatch_size=3,
            num_threads=8,
            track_stats=False,
            seed=0,
        )
        best = optimizer.compile(program, trainset=trainset, valset=heldout)
        api.handover(best)
        return best
    except Exception:
        return program
