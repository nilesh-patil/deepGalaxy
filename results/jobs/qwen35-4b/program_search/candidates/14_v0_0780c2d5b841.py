"""One call per question, all ten asked. The model replies with a plain word that stands for an answer (smooth /
disk / star, yes / no, tight / medium / loose, 1 / 2 / 3 / 4 / more / unsure, ...), not an option letter. The
vote fractions are the model's probabilities for those words as the first written token (expected value over
answer tokens), divided by their sum per question. A small model must map an option letter back to its meaning,
which may sharpen its answer. A word that is the answer itself may give probabilities closer to how a crowd
splits. Where two answers of a question would share a word, the question falls back to letters.

The words and the reply rule sit in their own input field, so the optimiser can only rewrite the question text.
GEPA runs once per question on a one-question module. Its metric is the frozen scorer's RMSE restricted to that
question, and its feedback writes out the volunteers' split against the reading. Four questions are tuned at a
time, and the program is handed over after each."""

import concurrent.futures
import random
import string
import threading

import dspy

from search import program_api as api

IDEA = "Answer-word probability readout (plain words like yes/no, smooth/disk/star instead of letters), all ten questions; GEPA per question with a per-question metric and vote-split feedback."

LETTERS = string.ascii_uppercase
WORKERS = 4
N_VAL = 24
N_TRAIN = 150
EXTRA_CALLS = 170

SIG = api.GalaxyVotes.append("choices", dspy.InputField(desc="the answers to choose from"), type_=str)

OVERRIDES = {
    "featured-or-disk": "disk",
    "artifact": "star",
    "dominant": "big",
    "obvious": "clear",
    "just-noticeable": "small",
    "in-between": "oval",
    "cigar-shaped": "long",
    "cigar": "long",
    "completely-round": "round",
    "no-bulge": "none",
    "more-than-4": "more",
    "cant-tell": "unsure",
}


def reply_words(question):
    answers = api.QUESTIONS[question]
    words = [OVERRIDES.get(a, a.split("-")[0].lower()) for a in answers]
    if len(set(words)) < len(words) or not all(words):
        return list(LETTERS[:len(answers)])
    return words


WORDS = {q: reply_words(q) for q in api.QUESTIONS}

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
    words = WORDS[question]
    lines = ["The answers, each with the word that stands for it:"]
    for word, answer in zip(words, api.QUESTIONS[question]):
        lines.append(f"{word}: the answer '{answer}'")
    lines.append("Think of one volunteer picked at random. Reply with only the word of the answer that volunteer "
                 "gave (one of: " + ", ".join(words) + "), in lower case, exactly as written, nothing else.")
    return "\n".join(lines)


CHOICES = {q: choices_text(q) for q in api.QUESTIONS}


def read(predictor, image, question):
    words = WORDS[question]
    probs = api.ask_probabilities(predictor, image, list(words), max_tokens=4, choices=CHOICES[question])
    return [probs.get(word) for word in words]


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


def percent_list(answers, vals):
    parts = []
    for a, v in zip(answers, vals):
        parts.append(f"{a} unread" if v is None else f"{a} {round(100 * v)}%")
    return ", ".join(parts)


def question_score(question, gold, split):
    keep = set(range(api.N_VALUES)[api.question_slice(question)])
    masked = [v if i in keep else None for i, v in enumerate(gold.fractions)]
    err = api.galaxy_rmse(gold.copy(fractions=masked), api.values({question: list(split)}))
    return 1.0 - err, err


def feedback(question, gold, split, err):
    answers = api.QUESTIONS[question]
    target = gold.fractions[api.question_slice(question)]
    try:
        votes = int((gold.votes or {}).get(question) or 0)
    except Exception:
        votes = 0
    text = f"Question '{question}'"
    if votes:
        text += f", answered by {votes} volunteers"
    text += (f". The volunteers split: {percent_list(answers, target)}. The model's reading split: "
             f"{percent_list(answers, split)}. Error {err:.2f} (lower is better).")
    gaps = [(v - t, a) for a, v, t in zip(answers, split, target) if v is not None]
    if gaps:
        over, under = max(gaps), min(gaps)
        if over[0] > 0.05:
            text += f" '{over[1]}' was read {round(100 * over[0])} points too high."
        if under[0] < -0.05:
            text += f" '{under[1]}' was read {round(-100 * under[0])} points too low."
    else:
        text += " No answer word could be read: the reply must start with one of the answer words."
    return text


def make_metric(question):
    k = len(api.QUESTIONS[question])

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        split = list(getattr(pred, "split", None) or [api.NO_VALUE] * k)
        score, err = question_score(question, gold, split)
        return dspy.Prediction(score=score, feedback=feedback(question, gold, split, err))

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
        order = order[:2]

    def tune(q):
        if api.time_left() < (60 if short else 200):
            return
        exs = sets[q]
        n_val = min(N_VAL, max(2, len(exs) // 3))
        valset, trainset = exs[:n_val], exs[n_val:n_val + N_TRAIN]
        if len(trainset) < 2:
            return
        budget = n_val + (6 if short else EXTRA_CALLS)
        with dspy.context(lm=lm):
            student = OneQuestion(q, program.ask[q].deepcopy())
            gepa = dspy.GEPA(
                metric=make_metric(q),
                reflection_lm=api.proposer_lm(),
                max_metric_calls=budget,
                reflection_minibatch_size=min(4, len(trainset)),
                num_threads=8,
                track_stats=False,
                seed=0,
            )
            found = gepa.compile(student, trainset=trainset, valset=valset)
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
