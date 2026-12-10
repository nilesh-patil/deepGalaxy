"""Per-question lettered multiple choice. All ten questions are asked, the vote fractions are read from
first-token probabilities over the answer letters, and each question is divided by its sum. The letters and the
reply rule sit in their own input field.

Whole-program MIPROv2 (an earlier candidate) had to score combinations of ten instructions with ten calls per
galaxy and found nothing. Here MIPROv2 (zero-shot: instruction proposals by the proposer model, then a Bayesian
search over them on minibatches of a pool hold-out) runs once per question, on a module holding only that
question's predictor. Its metric is the frozen scorer's RMSE restricted to that question, so a metric call is one
model call and each question's search sees many more galaxies. Three questions are tuned at a time, the
questions with the most scored cells first. The program is handed over after each finished question."""

import concurrent.futures
import random
import string
import threading

import dspy

from search import program_api as api

IDEA = "Letter-probability readout (all ten); MIPROv2 zero-shot instruction search run per question on a one-question module with a per-question metric, handing over after each question."

LETTERS = string.ascii_uppercase
WORKERS = 3
N_VAL = 30
N_TRAIN = 100

SIG = api.GalaxyVotes.append("choices", dspy.InputField(desc="the answers to choose from"), type_=str)

PARENTS = {}
for parent_answer, follow_ups in api.FOLLOW_UP.items():
    for follow_up in follow_ups:
        PARENTS.setdefault(follow_up, []).append(parent_answer)

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk or features, does it show features or a disk, or is the image a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on (a thin line or flat ellipse seen from the side)?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar (a straight elongated feature) through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd (a ring, lens, disturbance, dust lane, irregular shape, merger, overlapping object)?",
    "how-rounded": "How rounded is the galaxy: completely round, in between, or cigar-shaped?",
    "bulge-shape": "Seen edge-on, does the galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def instructions(question):
    lines = [
        "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers, members of the "
        "public looking at this same small image, were asked a question about it. Volunteers often disagree, "
        "especially for faint, small or ambiguous galaxies.",
        f"Question '{question}': " + HINTS.get(question, question.replace("-", " ") + "?"),
    ]
    if PARENTS.get(question):
        reached = " or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        lines.append(f"This question was only asked of volunteers who had answered {reached}; answer as one of "
                     "those volunteers would.")
    return "\n".join(lines)


def choices_text(question):
    lines = ["The answers:"]
    for letter, answer in zip(LETTERS, api.QUESTIONS[question]):
        lines.append(f"{letter}) {answer}")
    lines.append("Think of one volunteer picked at random. Reply with only the single capital letter of the "
                 "answer that volunteer gave, nothing else.")
    return "\n".join(lines)


CHOICES = {q: choices_text(q) for q in api.QUESTIONS}


def read(predictor, image, question):
    letters = list(LETTERS[:len(api.QUESTIONS[question])])
    probs = api.ask_probabilities(predictor, image, letters, max_tokens=4, choices=CHOICES[question])
    return [probs.get(letter) for letter in letters]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(SIG.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {q: read(self.ask[q], image, q) for q in api.QUESTIONS}
        return api.result(api.clip(api.normalise(api.values(found))))


class OneQuestion(dspy.Module):
    """One question's predictor on its own, read exactly as in Program."""

    def __init__(self, question, predictor):
        super().__init__()
        self.question = question
        self.predict = predictor

    def forward(self, image):
        vals = api.clip(api.normalise(api.values({self.question: read(self.predict, image, self.question)})))
        return dspy.Prediction(split=vals[api.question_slice(self.question)])


def has_target(example, question):
    return all(v is not None for v in example.fractions[api.question_slice(question)])


def make_metric(question):
    k = len(api.QUESTIONS[question])
    keep = set(range(api.N_VALUES)[api.question_slice(question)])

    def metric(gold, pred, trace=None):
        split = list(getattr(pred, "split", None) or [api.NO_VALUE] * k)
        masked = [v if i in keep else None for i, v in enumerate(gold.fractions)]
        err = api.galaxy_rmse(gold.copy(fractions=masked), api.values({question: split}))
        return 1.0 - err

    return metric


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(0).shuffle(pool)
    short = api.time_left() < 600
    lm = api.lm()
    lock = threading.Lock()
    state = {"best": program}

    sets = {}
    for q in api.QUESTIONS:
        exs = [ex for ex in pool if has_target(ex, q)]
        if len(exs) >= 4:
            sets[q] = exs
    order = sorted(sets, key=lambda q: len(sets[q]) * len(api.QUESTIONS[q]), reverse=True)
    if short:
        order = order[:1]

    def tune(q):
        if api.time_left() < (60 if short else 180):
            return
        exs = sets[q]
        n_val = min(N_VAL, max(2, len(exs) // 3))
        valset, trainset = exs[:n_val], exs[n_val:n_val + N_TRAIN]
        if len(trainset) < 2:
            return
        settings = dict(
            trainset=trainset,
            valset=valset,
            num_trials=2 if short else 12,
            max_bootstrapped_demos=0,
            max_labeled_demos=0,
            minibatch=not short and n_val > 15,
            minibatch_size=min(15, n_val),
            minibatch_full_eval_steps=4,
            program_aware_proposer=False,
            data_aware_proposer=False,
            tip_aware_proposer=True,
            fewshot_aware_proposer=False,
        )
        with dspy.context(lm=lm):
            tuner = dspy.MIPROv2(
                metric=make_metric(q),
                prompt_model=api.proposer_lm(),
                task_model=lm,
                auto=None,
                num_candidates=2 if short else 6,
                max_bootstrapped_demos=0,
                max_labeled_demos=0,
                num_threads=8,
                track_stats=False,
                seed=0,
                verbose=False,
            )
            student = OneQuestion(q, program.ask[q].deepcopy())
            try:
                found = tuner.compile(student, requires_permission_to_run=False, **settings)
            except TypeError:
                found = tuner.compile(OneQuestion(q, program.ask[q].deepcopy()), **settings)
        text = found.predict.signature.instructions
        with lock:
            new = state["best"].deepcopy()
            new.ask[q].signature = new.ask[q].signature.with_instructions(text)
            state["best"] = new
            api.handover(new)

    def guarded(q):
        try:
            tune(q)
        except Exception:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as runner:
        list(runner.map(guarded, order))
    return state["best"]
