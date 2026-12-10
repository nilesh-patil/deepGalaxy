"""One yes/no call per answer for all 30 answers, all through one shared predictor. The question (with its
possible answers) and the candidate answer arrive as input fields, so the whole program has a single
instruction. Each reply is read as the expected value over the yes/no answer tokens, and each question's
values are divided by their sum and clipped. GEPA, with the proposer as reflection model and api.metric's
feedback (worst questions per galaxy), rewrites that one instruction on the program pool. Calibration across
answers is mostly a matter of wording, which is what GEPA can change. If GEPA fails, a small zero-shot MIPROv2
run is tried. The zero-shot program is handed over first. Unread places stay empty."""

import random

import dspy

from search import program_api as api

IDEA = "Shared yes/no predictor (question/answer as input fields) over all 30 answers, expected value over yes/no tokens, single instruction rewritten by GEPA."

YES_NO = {"yes": 1, "Yes": 1, "no": 0, "No": 0}
OPTIONS = list(YES_NO)
QFIELD = "volunteer_question"
AFIELD = "candidate_answer"

BASE = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. The "
        "volunteer_question line gives a question the volunteers were asked and its possible answers; the "
        "candidate_answer line names one of those answers. Looking carefully at this particular galaxy, would a "
        "typical volunteer choose the candidate answer? Reply with yes or no and nothing else.")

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


def key(q, a):
    return q + "::" + a


def question_text(q):
    return QTEXT.get(q, q) + " Possible answers: " + ", ".join(api.QUESTIONS[q]) + "."


def answer_text(q, a):
    hint = AHINT.get(key(q, a))
    return f"'{a}'" + (f" ({hint})" if hint else "")


def signature():
    sig = api.GalaxyVotes.append(QFIELD, dspy.InputField(desc="the question volunteers were asked"), type_=str)
    sig = sig.append(AFIELD, dspy.InputField(desc="one possible answer to that question"), type_=str)
    return sig.with_instructions(BASE)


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
        self.judge = dspy.Predict(signature())

    def forward(self, image):
        found = {}
        for q in api.QUESTIONS:
            qt = question_text(q)
            found[q] = [expected(api.ask_probabilities(self.judge, image, OPTIONS, max_tokens=2,
                                                       **{QFIELD: qt, AFIELD: answer_text(q, a)}), YES_NO)
                        for a in api.QUESTIONS[q]]
        return api.result(api.clip(api.normalise(api.values(found))))


def run_mipro(program, trainset, heldout):
    optimizer = dspy.MIPROv2(
        metric=api.metric,
        prompt_model=api.proposer_lm(),
        task_model=api.lm(),
        auto=None,
        num_candidates=4,
        max_bootstrapped_demos=0,
        max_labeled_demos=0,
        num_threads=8,
        verbose=False,
        track_stats=False,
    )
    settings = dict(
        trainset=trainset,
        valset=heldout,
        num_trials=6,
        minibatch=False,
        data_aware_proposer=False,
        program_aware_proposer=False,
        fewshot_aware_proposer=False,
        tip_aware_proposer=True,
    )
    try:
        return optimizer.compile(program, requires_permission_to_run=False, **settings)
    except TypeError as err:
        if "requires_permission_to_run" not in str(err):
            raise
        return optimizer.compile(program, **settings)


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(0).shuffle(pool)
    short = api.time_left() < 600
    n_hold = min(12, max(4, len(pool) // 3))
    heldout = pool[:n_hold]
    trainset = pool[n_hold:n_hold + 60]
    try:
        optimizer = dspy.GEPA(
            metric=api.metric,
            reflection_lm=api.proposer_lm(),
            max_metric_calls=20 if short else 140,
            reflection_minibatch_size=3,
            num_threads=8,
            track_stats=False,
            seed=0,
        )
        best = optimizer.compile(program, trainset=trainset, valset=heldout)
        api.handover(best)
        return best
    except Exception:
        pass
    if short or api.time_left() < 500:
        return program
    try:
        best = run_mipro(program, trainset, heldout)
        api.handover(best)
        return best
    except Exception:
        return program
