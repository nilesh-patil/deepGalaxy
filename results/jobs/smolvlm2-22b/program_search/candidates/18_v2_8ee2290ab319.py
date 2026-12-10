"""Four one-token calls per galaxy. Each asks: imagine five Galaxy Zoo volunteers looked at this image; how many
of them would give one named answer, the rest giving the other? The reply is one digit from 0 to 5, and the
instruction says what share each digit stands for (0 is 0%, 1 is 20%, ... 5 is 100%). The galaxy's values are
the expected split over the model's probabilities of the six digit tokens. Digit d stands for the split
(d of five chose the named answer, the other five minus d chose the other answer), so each call gives both
answers of what it asked.

The calls cover smooth-or-featured (featured-or-disk against smooth; artifact is not asked and stays without a
value) and three two-answer follow-up questions (disk-edge-on, bar, and the next two-answer question). Values are
clipped. There is no optimisation step.

Why: letter and Yes/No readouts put almost all probability on one option, so they came out 0 or 1, the same for
every galaxy. A count asks directly for a split, and the expected value over the digits is graded, so it can move
with the image. Four one-token calls score in about 800 s.

Note on the failed short trial: the reported error ("failed to run command '.../pixi/bin/pixi': No such file or
directory") came from the harness environment (the pixi launcher is missing on the machine running the trial),
not from this file; it never got as far as running the file. The file is unchanged in substance. The only change
is that a call which raises (a refused or failed request) now leaves that question without a value instead of
crashing the whole candidate; no number is put in its place."""

import dspy

from search import program_api as api

IDEA = ("Four one-token 'how many of five volunteers chose A (the rest B)' calls (smooth-or-featured featured vs "
        "smooth, plus three two-answer questions); values are the expected split over the digit-token "
        "probabilities; no optimisation.")

FIVE = 5
DIGITS = [str(d) for d in range(FIVE + 1)]
SF = api.FIRST_QUESTION

PREAMBLE = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as Galaxy Zoo volunteers saw it: small "
            "and a little blurry, centred in the frame. Imagine that five volunteers looked at it. Volunteers often "
            "disagree when a feature is faint, small or unclear, so the five are often split. ")

SCALE = ("\nReply with one digit from 0 to 5 and nothing else: 0 means none of the five (0%), 1 means one of the "
         "five (20%), 2 means 40%, 3 means 60%, 4 means 80%, 5 means all five (100%).")

SF_WORDING = ("They were asked whether the galaxy is simply smooth (a featureless fuzzy round or oval glow fading out "
              "evenly from a bright centre) or shows features or a disk (spiral arms, a bar, a flat disk, perhaps "
              "seen edge-on as a thin streak, clumps, a ring or a dust lane). How many of the five would say it "
              "shows features or a disk? The others would say it is smooth.")

WORDING = {
    "disk-edge-on": "They were asked: could this be a disk viewed exactly edge-on, a thin streak, needle or narrow "
                    "lens shape seen from the side?",
    "bar": "They were asked: is there a bar, a straight bright elongated feature running through the centre of the "
           "galaxy?",
    "has-spiral-arms": "They were asked: is there any sign of a spiral arm pattern?",
    "something-odd": "They were asked: is there anything odd, such as a ring, a merger, a tidal tail, a dust lane "
                     "or a disturbed shape?",
}


def plan():
    rows = [(SF, "featured-or-disk", "smooth", PREAMBLE + SF_WORDING + SCALE)]
    binaries = [q for q in api.QUESTIONS if q != SF and len(api.QUESTIONS[q]) == 2]
    order = [q for q in binaries if q != "has-spiral-arms"] + [q for q in binaries if q == "has-spiral-arms"]
    for q in order[:3]:
        a, b = api.QUESTIONS[q]
        text = (PREAMBLE + WORDING.get(q, "They were asked: '" + q + "'.") + " How many of the five would answer '"
                + a + "'? The others would answer '" + b + "'." + SCALE)
        rows.append((q, a, b, text))
    return rows


PLAN = plan()


def read(probs, token):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    v = probs.get(token)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return api.NO_VALUE


def split(probs):
    total, named, other = 0.0, 0.0, 0.0
    for d in range(FIVE + 1):
        p = read(probs, str(d))
        if p is None:
            continue
        total += p
        named += p * d / FIVE
        other += p * (FIVE - d) / FIVE
    if total <= 0:
        return api.NO_VALUE, api.NO_VALUE
    return named / total, other / total


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.asks = [dspy.Predict(api.GalaxyVotes.with_instructions(row[3])) for row in PLAN]

    def forward(self, image):
        found = {}
        for row, predictor in zip(PLAN, self.asks):
            q, a, b = row[0], row[1], row[2]
            try:
                probs = api.ask_probabilities(predictor, image, DIGITS, max_tokens=1)
            except Exception:
                probs = None
            named, other = split(probs)
            answers = list(api.QUESTIONS[q])
            vals = [api.NO_VALUE] * len(answers)
            vals[answers.index(a)] = named
            vals[answers.index(b)] = other
            found[q] = vals
        return api.result(api.clip(api.values(found)))
