"""Per-question lettered multiple choice, all ten questions asked, the vote fractions read from the model's
first-token probabilities over the answer letters and divided by their sum. GEPA (reflection with the proposer
model, using the metric's per-question feedback) rewrites the ten instructions. It runs as a chain of short GEPA
runs, each started from the previous best and each handing its result over, so the clock never leaves the step
without a handed-over program. A GEPA run that fails ends the step with the last good program."""

import random
import string

import dspy

from search import program_api as api

IDEA = "Per-question letter-probability readout (all ten asked) whose instructions GEPA rewrites in short chained runs, handing over after each."

LETTERS = string.ascii_uppercase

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


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(0).shuffle(pool)
    n_val = min(20, max(3, len(pool) // 4))
    valset = pool[:n_val]
    trainset = pool[n_val:n_val + 300]
    current = program
    run = 0
    while api.time_left() > 200:
        run += 1
        try:
            gepa = dspy.GEPA(
                metric=api.metric,
                reflection_lm=api.proposer_lm(),
                max_metric_calls=n_val + 60,
                reflection_minibatch_size=3,
                num_threads=16,
                track_stats=False,
                seed=run,
            )
            current = gepa.compile(current, trainset=trainset, valset=valset)
        except Exception:
            break
        api.handover(current)
    return current


# --- added for variant B (by hand, before the search; nothing above this line changed) ---------------------------
import random as _b_random
import re as _b_re

# The config of the text-route round the model's stage b adapter came from (the config of round 1 of the config search (stage b's round); fields of variant B only).
CONFIG = {'image_size': 448, 'processor_kwargs': {}, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0002, 'batch_size': 2, 'grad_accum': 4, 'grad_checkpoint': False, 'augment': 'flip_rot90', 'warmup_steps': 20, 'weight_decay': 0.0, 'seed': 0}


def _b_shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def _b_line(question, fractions):
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], _b_shares(question, fractions)))


def _b_ten_lines(fractions):
    return "\n".join(_b_line(q, fractions) for q in api.QUESTIONS)


def _b_draw(request_text, question, fractions, shares):
    """One answer index drawn from ``shares`` with a generator seeded by the request text and the question's
    fractions: the same request and fractions always give the same draw; over many galaxies the answers come
    out in the volunteers' proportions."""
    seed = request_text + "|" + question + "|" + repr([None if v is None else round(v, 6)
                                                       for v in fractions[api.question_slice(question)]])
    u = _b_random.Random(seed).random()
    total = 0.0
    for i, s in enumerate(shares):
        total += s
        if u < total:
            return i
    return len(shares) - 1


# A passage of each question's instruction (as saved in program.json) found in no other instruction: it tells
# which question a request asks.
_B_MARKS = {
    'smooth-or-featured': 's is an image of a galaxy from the Sloan Digital Sky Survey ',
    'disk-edge-on': 'You will see a small colour image (about 424x424 pixels) of ',
    'has-spiral-arms': "ecially for faint, small or ambiguous galaxies.\nQuestion 'ha",
    'bar': 'You are shown a small colour (gri composite) image of a gala',
    'bulge-size': 'You will see a small colour (gri composite) image of a galax',
    'something-odd': 'You are looking at a small colour image of a galaxy from the',
    'how-rounded': "ecially for faint, small or ambiguous galaxies.\nQuestion 'ho",
    'bulge-shape': "pecially for faint, small or ambiguous galaxies.\nQuestion 'b",
    'spiral-winding': "y for faint, small or ambiguous galaxies.\nQuestion 'spiral-w",
    'spiral-arm-count': "y for faint, small or ambiguous galaxies.\nQuestion 'spiral-a",
}


def _b_question(request_text):
    found = [q for q, mark in _B_MARKS.items() if mark in request_text]
    return found[0] if len(found) == 1 else None


def target_reply(request_text, fractions):
    """A lettered request (one question, read from the probabilities of the answer letter) gets one capital
    letter: the answer of one volunteer drawn at random in the volunteers' proportions for this galaxy, with a
    draw fixed by the request text and the fractions (so over many galaxies the letters come out in the
    volunteers' proportions, which is what the probability readout reads). A question nobody was asked for this
    galaxy (fractions None) is drawn from equal shares. The question of a request is told by a passage of its
    instruction. A request of no known question gets the ten lines "<question>: <answer>=N ..." (whole
    percentages, equal shares where nobody was asked)."""
    question = _b_question(request_text)
    if question is None:
        return _b_ten_lines(fractions)
    i = _b_draw(request_text, question, fractions, _b_shares(question, fractions))
    return "ABCDEFGHIJ"[i]
