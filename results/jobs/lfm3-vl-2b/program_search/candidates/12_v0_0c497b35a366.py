"""First one short call writes what is visible in the galaxy: shape, disk, arms, bar, bulge, disturbance. It is
capped at a few dozen new tokens through the predictor's max_tokens. Then the per-answer 'how many of ten
volunteers' calls of 35d33753138 each get the image plus those notes as a 'notes' line. The value is the
expected digit over the 0-9 token probabilities, as tens of percent, divided by its sum per question and
clipped.

Seen alone, the image gives near-uniform counts. A written statement such as 'two clear spiral arms, no bar'
should pull the counts for this galaxy apart. 67329e7eb627 failed on time because its second call wrote a long
ten-line reply. Here the second stage is 30 one-token reads, and the note is capped.

The optimisation step first hands over the program with notes switched off (the note instruction set to the
OFF text, so no note is written): the plain digit reader. It then scores two note instructions, a free
description and a short checklist, on held-out pool galaxies with api.metric. A variant is handed over only if
it beats the best so far and its measured time projects the 300-galaxy scoring well under the limit.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Describe-then-digits: one capped call writes visible features, then 30 per-answer 'how many of ten' "
        "digit-probability calls see image + notes; note instruction (or none) picked on api.metric, time-guarded.")

DIGITS = [str(d) for d in range(10)]
LIMIT = 950.0
NOTE_TOKENS = 80

OFF = "(No notes are written in this program.)"

DESCRIBE = ("Describe the galaxy at the centre of this Sloan Digital Sky Survey image in at most 40 words: is it "
            "a smooth featureless blob or does it show a disk or structure; its shape (round, oval, cigar-like, or "
            "a thin edge-on streak); spiral arms and how many; a bar through the centre; how big the central bulge "
            "is; any disturbance, tidal tail or merging neighbour; or a star or image defect instead of a galaxy. "
            "Say only what you can actually see, and say when something is unclear.")

DESCRIBE_LIST = ("Look at the galaxy at the centre of this Sloan Digital Sky Survey image and answer each item in "
                 "one to three words, one item per line, saying 'unclear' where you cannot tell:\n"
                 "smooth or featured:\nshape:\nedge-on disk:\nspiral arms:\nbar:\nbulge:\n"
                 "disturbed or merging:\nstar or image defect:")


def nice(name):
    return name.replace("-", " ")


def parents(question):
    return [(pq, pa) for (pq, pa), follows in api.FOLLOW_UP.items() if question in follows]


def context(question):
    ps = parents(question)
    if not ps:
        return ""
    said = " or ".join(f"'{nice(a)}' to '{nice(p)}'" for p, a in ps)
    return f" This question was asked only of volunteers who had answered {said}."


def instruction(question, answer):
    answers = ", ".join(f"'{nice(x)}'" for x in api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            f"Ten Galaxy Zoo volunteers were asked '{nice(question)}' with the possible answers {answers}."
            f"{context(question)} Volunteers often disagree when a galaxy is unclear. An observer's notes on "
            "this galaxy are given on the 'notes' line below; use them together with the image.\n"
            f"Judging from this galaxy, how many of the ten volunteers answered '{nice(answer)}'? "
            "Reply with a single digit from 0 to 9 (9 means nine or all ten), nothing else.")


def key(question, answer):
    return question + "__" + answer


def expected_fraction(probs):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    weight, mass = 0.0, 0.0
    for d in DIGITS:
        p = probs.get(d)
        if isinstance(p, (int, float)):
            weight += int(d) * float(p)
            mass += float(p)
    if mass <= 0:
        return api.NO_VALUE
    return (weight / mass) / 10.0


def answer_signature(question, answer):
    return api.GalaxyVotes.with_instructions(instruction(question, answer)).append(
        "notes", dspy.InputField(desc="an observer's short notes on the galaxy in the image"), type_=str)


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.describe = dspy.Predict(api.GalaxyVotes.with_instructions(DESCRIBE), max_tokens=NOTE_TOKENS)
        self.per_answer = {key(q, a): dspy.Predict(answer_signature(q, a)) for q, a in api.ANSWERS}

    def forward(self, image):
        notes = ""
        if self.describe.signature.instructions.strip() != OFF:
            notes = (api.ask(self.describe, image) or "").strip()[:600]
        if not notes:
            notes = "none"
        found = {q: [] for q in api.QUESTIONS}
        for q, a in api.ANSWERS:
            probs = api.ask_probabilities(self.per_answer[key(q, a)], image, DIGITS, max_tokens=2, notes=notes)
            found[q].append(expected_fraction(probs))
        return api.result(api.clip(api.normalise(api.values(found))))


def variant(program, text):
    cand = program.deepcopy()
    cand.describe.signature = cand.describe.signature.with_instructions(text)
    return cand


def timed_score(program, devset):
    started = time.time()
    r = dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)(program)
    s = float(getattr(r, "score", r))
    elapsed = time.time() - started
    return s, elapsed / max(1, len(devset)) * 300.0, elapsed


def optimise(program):
    off = variant(program, OFF)
    api.handover(off)
    pool = api.pool()
    random.Random(4).shuffle(pool)
    n = len(pool)
    nval = min(64, max(4, n // 2))
    valset = pool[:nval]
    try:
        best_score, _, spent = timed_score(off, valset)
    except Exception:
        return off
    best = off
    for text in (DESCRIBE, DESCRIBE_LIST):
        left = api.time_left()
        if not math.isinf(left) and left < 3.0 * spent + 30.0:
            break
        cand = variant(program, text)
        try:
            s, projected, _ = timed_score(cand, valset)
        except Exception:
            continue
        if projected <= LIMIT and s > best_score:
            best, best_score = cand, s
            api.handover(best)
    return best
