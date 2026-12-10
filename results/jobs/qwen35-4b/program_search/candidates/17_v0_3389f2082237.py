"""Per-question lettered multiple choice, all ten questions asked, the vote fractions read from the model's
first-token probabilities over the answer letters (expected value over answer tokens) and divided by their sum.
This is the readout of the best candidate so far (ff086c17cd70).

The change is in what GEPA's reflection sees. GEPA rewrites one predictor (one question) at a time. The metric
here uses GEPA's ``pred_name`` to find which question that predictor asks. Its feedback writes out that
question's own volunteer split against the reading for each galaxy, and which answer was read too high or too
low. The default feedback only names the three worst questions of the whole galaxy. The score is unchanged (the
frozen scorer's 1 - RMSE of the galaxy).

GEPA runs as a chain of short runs, each started from the previous best and handing over its result. A rewrite
is kept only while the instructions stay short (at most LENGTH_FACTOR times the seed's total length). The best
earlier candidate's long rewritten instructions brought its scoring near the time limit."""

import random
import string

import dspy

from search import program_api as api

IDEA = "Letter-probability readout (all ten) with chained whole-program GEPA whose feedback, via pred_name, gives each predictor its own question's volunteer split vs reading; instruction-length guard."

LETTERS = string.ascii_uppercase
LENGTH_FACTOR = 1.6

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
    answers = api.QUESTIONS[question]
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
    lines.append("The answers:")
    for letter, answer in zip(LETTERS, answers):
        lines.append(f"{letter}) {answer}")
    lines.append("Think of one volunteer picked at random. Reply with only the single capital letter of the "
                 "answer that volunteer gave, nothing else.")
    return "\n".join(lines)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q, answers in api.QUESTIONS.items():
            letters = list(LETTERS[:len(answers)])
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=4)
            found[q] = [probs.get(letter) for letter in letters]
        return api.result(api.clip(api.normalise(api.values(found))))


QUESTION_NAMES = sorted(api.QUESTIONS, key=len, reverse=True)


def question_of(pred_name):
    if not pred_name:
        return None
    name = str(pred_name)
    for q in QUESTION_NAMES:
        if q in name:
            return q
    return None


def split_text(answers, vals):
    return ", ".join(f"{a} unread" if v is None else f"{a} {round(100 * v)}%" for a, v in zip(answers, vals))


def question_feedback(question, gold, vals):
    sl = api.question_slice(question)
    answers = api.QUESTIONS[question]
    target = list(gold.fractions[sl])
    mine = list(vals[sl])
    if any(t is None for t in target):
        return (f"No volunteer was asked '{question}' for this galaxy, so this question's reading was not scored "
                "here.")
    text = (f"Question '{question}': the volunteers split {split_text(answers, target)}; the reading split "
            f"{split_text(answers, mine)}.")
    gaps = [(v - t, a) for a, v, t in zip(answers, mine, target) if v is not None]
    if not gaps:
        return text + " No answer letter could be read: the reply must start with one of the answer letters."
    over, under = max(gaps), min(gaps)
    if over[0] > 0.05:
        text += f" '{over[1]}' was read {round(100 * over[0])} points too high."
    if under[0] < -0.05:
        text += f" '{under[1]}' was read {round(-100 * under[0])} points too low."
    if over[0] <= 0.05 and under[0] >= -0.05:
        text += " This reading was close."
    return text


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    res = api.metric(gold, pred, trace)
    score = float(getattr(res, "score", res))
    general = str(getattr(res, "feedback", "") or "")
    q = question_of(pred_name)
    if q is None:
        return dspy.Prediction(score=score, feedback=general)
    try:
        vals = api.clip(list(api.values_of(pred)))
        text = question_feedback(q, gold, vals)
    except Exception:
        text = general
    return dspy.Prediction(score=score, feedback=text + " Whole galaxy: " + general)


def instruction_length(program):
    return sum(len(p.signature.instructions) for _, p in program.named_predictors())


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(0).shuffle(pool)
    n_val = min(24, max(3, len(pool) // 4))
    valset = pool[:n_val]
    trainset = pool[n_val:n_val + 300]
    limit = LENGTH_FACTOR * instruction_length(program)
    best = program
    run = 0
    while api.time_left() > 200:
        run += 1
        try:
            gepa = dspy.GEPA(
                metric=metric,
                reflection_lm=api.proposer_lm(),
                max_metric_calls=n_val + 60,
                reflection_minibatch_size=3,
                num_threads=16,
                track_stats=False,
                seed=run,
            )
            found = gepa.compile(best, trainset=trainset, valset=valset)
        except Exception:
            break
        if instruction_length(found) <= limit:
            best = found
            api.handover(best)
    return best
