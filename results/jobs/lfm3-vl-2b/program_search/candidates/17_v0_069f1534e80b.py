"""The per-question 'how many of ten volunteers' digit reader of d00aa942dabc, with its wording (the 'choice'
line says what each answer looks like, and each question carries a plain note on rare answers). This file walks
the question tree instead of asking every question.

Each answer gets one short call. The value is the expected digit over the 0-9 token probabilities, as tens of
percent. The model's greedy reply is the most probable digit. The follow-up questions of an answer are asked
only where that greedy reply is not 0, the same rule as the example tree walk (follow every answer the reply did
not rule out). A question the walk does not reach stays without values.

Values are divided by their sum per question and clipped. Fewer calls per galaxy make every GEPA rollout
cheaper, so the optimisation step gets more GEPA iterations in its 1200 s. GEPA runs in time-sized chunks, and a
chunk is handed over only if the measured time projects the 300-galaxy scoring under the limit.
"""

import math
import random
import time

import dspy

from search import program_api as api

IDEA = ("Tree walk on the d00aa942dabc digit reader: follow-ups asked only where the greedy digit is not 0, "
        "expected digit as the value; cheaper rollouts give GEPA more iterations, time-guarded handovers.")

DIGITS = [str(d) for d in range(10)]
LIMIT = 900.0

MEANING = {
    ("smooth-or-featured", "smooth"): "a smooth, featureless blob of light that fades evenly outward, with no disk, arms, bar or clumps",
    ("smooth-or-featured", "featured-or-disk"): "shows a disk or any structure: spiral arms, a bar, a ring, dust lanes, clumps, or a flat disk seen edge-on",
    ("smooth-or-featured", "artifact"): "not a galaxy at all: a star, a satellite trail or an image defect",
    ("disk-edge-on", "yes"): "the disk is seen from the side, as a thin streak or a narrow needle of light",
    ("disk-edge-on", "no"): "the disk is seen face-on or tilted, not as a thin streak",
    ("has-spiral-arms", "yes"): "curved bright arms winding out from the centre are visible",
    ("has-spiral-arms", "no"): "no spiral arm pattern is visible",
    ("bar", "yes"): "a straight, elongated bright band runs through the centre",
    ("bar", "no"): "no straight bar runs through the centre",
    ("bar", "strong"): "a clear, prominent straight bar runs through the centre",
    ("bar", "weak"): "a faint, short straight bar runs through the centre",
    ("bulge-size", "none"): "no central bulge at all, the disk is flat to the centre",
    ("bulge-size", "no"): "no central bulge at all, the disk is flat to the centre",
    ("bulge-size", "no-bulge"): "no central bulge at all, the disk is flat to the centre",
    ("bulge-size", "just-noticeable"): "a small central bulge, only just noticeable",
    ("bulge-size", "small"): "a small central bulge, only just noticeable",
    ("bulge-size", "obvious"): "a clear, obvious central bulge",
    ("bulge-size", "moderate"): "a clear central bulge of moderate size",
    ("bulge-size", "large"): "a large central bulge",
    ("bulge-size", "dominant"): "a bulge so big that it dominates the whole galaxy",
    ("how-rounded", "completely-round"): "a circular blob",
    ("how-rounded", "round"): "a circular blob",
    ("how-rounded", "in-between"): "an oval, elongated but not long and thin",
    ("how-rounded", "cigar-shaped"): "very elongated, long and thin like a cigar",
    ("how-rounded", "cigar"): "very elongated, long and thin like a cigar",
    ("edge-on-bulge", "rounded"): "a rounded bulge swelling out at the centre of the edge-on disk",
    ("edge-on-bulge", "boxy"): "a boxy, square-looking bulge at the centre of the edge-on disk",
    ("edge-on-bulge", "none"): "a thin line with no bulge at its centre",
    ("edge-on-bulge", "no-bulge"): "a thin line with no bulge at its centre",
    ("bulge-shape", "rounded"): "a rounded bulge swelling out at the centre of the edge-on disk",
    ("bulge-shape", "boxy"): "a boxy, square-looking bulge at the centre of the edge-on disk",
    ("bulge-shape", "none"): "a thin line with no bulge at its centre",
    ("bulge-shape", "no-bulge"): "a thin line with no bulge at its centre",
    ("spiral-winding", "tight"): "arms wrapped closely around the centre",
    ("spiral-winding", "medium"): "arms neither tightly nor loosely wound",
    ("spiral-winding", "loose"): "arms opening out widely from the centre",
    ("spiral-arm-count", "1"): "exactly one spiral arm",
    ("spiral-arm-count", "2"): "exactly two spiral arms",
    ("spiral-arm-count", "3"): "exactly three spiral arms",
    ("spiral-arm-count", "4"): "exactly four spiral arms",
    ("spiral-arm-count", "more-than-4"): "more than four spiral arms",
    ("spiral-arm-count", "cant-tell"): "the arms are too faint or unclear to count",
    ("merging", "none"): "undisturbed, no sign of interaction with another galaxy",
    ("merging", "minor-disturbance"): "slightly disturbed: a mild asymmetry or a faint tidal feature",
    ("merging", "major-disturbance"): "strongly disturbed: a heavily distorted shape or long tidal tails",
    ("merging", "merger"): "two galaxies overlapping or joined together",
    ("merging", "yes"): "the galaxy is disturbed or merging with another one",
    ("merging", "no"): "the galaxy looks undisturbed",
}

QUESTION_NOTE = {
    "smooth-or-featured": ("Almost every image shows a real galaxy, so very few volunteers ever choose 'artifact'. "
                           "Small, faint or fuzzy galaxies are usually called smooth."),
    "disk-edge-on": "Only galaxies that look like a thin streak are called edge-on; most disks are not edge-on.",
    "has-spiral-arms": "Volunteers say yes whenever any arm pattern can be made out.",
    "bar": "Most disk galaxies show no bar; a bar has to be a clear straight band through the centre.",
    "bulge-size": "The extreme answers, no bulge at all and a dominant bulge, are chosen less often than the middle ones.",
    "how-rounded": "Very few smooth galaxies are long and thin like a cigar; most are round or in between.",
    "edge-on-bulge": "A boxy bulge is rare.",
    "bulge-shape": "A boxy bulge is rare.",
    "spiral-winding": "Volunteers often split between neighbouring answers.",
    "spiral-arm-count": ("Two arms is by far the most common answer; when the arms are faint, many volunteers choose "
                         "that they cannot tell; more than four arms is rare."),
    "merging": "Most galaxies show no sign of merging or disturbance; mergers are rare.",
}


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


def choice_text(question, answer):
    meaning = MEANING.get((question, answer))
    if meaning:
        return f"'{nice(answer)}' ({meaning})"
    return f"'{nice(answer)}'"


def instructions(question):
    answers = ", ".join(f"'{nice(x)}'" for x in api.QUESTIONS[question])
    note = QUESTION_NOTE.get(question, "")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey; the galaxy is at the centre. "
            f"Ten Galaxy Zoo volunteers were asked '{nice(question)}' with the possible answers {answers}."
            f"{context(question)} {note} Volunteers agree when the galaxy is clear and split when it is unclear: "
            "an answer that plainly does not fit gets 0, one that plainly fits gets 8 or 9, and in-between counts "
            "are for galaxies that are hard to judge.\n"
            "Judging from this image, how many of the ten volunteers chose the answer described on the 'choice' "
            "line below? Reply with a single digit from 0 to 9 (9 means nine or all ten), nothing else.")


def signature(question):
    return api.GalaxyVotes.with_instructions(instructions(question)).append(
        "choice", dspy.InputField(desc="the answer whose number of volunteers (out of ten) to estimate"), type_=str)


def read(probs):
    """The expected digit as a fraction, and the greedy (most probable) digit."""
    if not isinstance(probs, dict):
        return api.NO_VALUE, None
    weight, mass, top, top_p = 0.0, 0.0, None, -1.0
    for d in DIGITS:
        p = probs.get(d)
        if isinstance(p, (int, float)):
            weight += int(d) * float(p)
            mass += float(p)
            if float(p) > top_p:
                top_p, top = float(p), int(d)
    if mass <= 0:
        return api.NO_VALUE, None
    return (weight / mass) / 10.0, top


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.per_question = {q: dspy.Predict(signature(q)) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked or q not in self.per_question:
                continue
            asked.add(q)
            vals, follow = [], []
            for a in api.QUESTIONS[q]:
                probs = api.ask_probabilities(self.per_question[q], image, DIGITS, max_tokens=2,
                                              choice=choice_text(q, a))
                v, greedy = read(probs)
                vals.append(v)
                if greedy is None or greedy > 0:
                    follow.append(a)
            found[q] = vals
            for a in follow:
                todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


def remaining():
    left = api.time_left()
    return 600.0 if math.isinf(left) else left


def timed(program, devset):
    started = time.time()
    dspy.Evaluate(devset=devset, metric=api.metric, num_threads=16, display_progress=False)(program)
    elapsed = time.time() - started
    return elapsed, elapsed / max(1, len(devset)) * 300.0


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(11).shuffle(pool)
    n = len(pool)
    nval = min(16, max(2, n // 3))
    valset = pool[:nval]
    trainset = pool[nval:nval + 300]
    if not trainset:
        return program

    probe = trainset[:16]
    per = 5.0
    try:
        elapsed, _ = timed(program, probe)
        per = max(elapsed / 3.0, 0.5)
    except Exception:
        pass

    best = program
    first = True
    chunk = 0
    while True:
        left = remaining()
        calls = int(0.5 * left / per)
        if first:
            calls = min(calls, 100)
        calls = min(calls, 400)
        if calls < nval + 10 or left < 90:
            break
        try:
            gepa = dspy.GEPA(metric=api.metric, max_metric_calls=calls, reflection_lm=api.proposer_lm(),
                             reflection_minibatch_size=3, num_threads=16, track_stats=False, seed=chunk)
            started = time.time()
            cand = gepa.compile(best, trainset=trainset, valset=valset)
            per = max(0.5, (time.time() - started) / max(1, calls))
        except Exception:
            break
        first = False
        chunk += 1
        if remaining() < 45:
            break
        try:
            _, projected = timed(cand, probe)
        except Exception:
            projected = math.inf
        if projected <= LIMIT:
            best = cand
            api.handover(best)
        else:
            break
    return best
