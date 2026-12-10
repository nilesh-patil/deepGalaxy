# Note: the short-trial failure ("failed to run command '.../.pixi/bin/pixi': No such file or directory") came
# from the harness's launcher, which could not find the pixi binary. It is not an error in this file, so the
# program and optimisation step below are unchanged. Re-run the trial once pixi is installed at the path the
# launcher expects, or the launcher is pointed at the installed binary.
"""Four one-token calls per galaxy. There is one call per smooth-or-featured answer: how many of five imagined
volunteers would answer smooth, features or disk, or star or artifact. One digit 0-5 comes back, and the
instruction says each digit's share (0%, 20%, ... 100%). Each value is the expected share over the model's
probabilities of the six digit tokens, and the three are divided by their sum. One more call asks how many of
the five would answer that the galaxy is a disk seen edge-on, the others answering no. Its value is the expected
split over the digits (digit d stands for d of five yes and the other five minus d no). The other questions are
left without a value.

dspy.GEPA rewrites the four instructions on the program pool with a text-only proposer. The proposer sees what
each digit stands for, the model's replies, the metric feedback and the volunteers' true percentages, never the
images. It is asked to make the model's expected count follow how volunteers split. The digit-reply line is
appended to every rewritten instruction, so the readout cannot break. The unoptimised program is handed over
first, then the best one after every round."""

import random

import dspy

from search import program_api as api

IDEA = ("Per smooth-or-featured answer 'how many of five volunteers' (expected value over digit probabilities, "
        "divided by their sum) plus a disk-edge-on split digit; GEPA rewrites the four instructions; handover "
        "after every round.")

FIVE = 5
DIGITS = [str(d) for d in range(FIVE + 1)]
SF = api.FIRST_QUESTION
EDGE = "disk-edge-on"

PREAMBLE = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as Galaxy Zoo volunteers saw it: small "
            "and a little blurry, centred in the frame. Imagine that five volunteers looked at it. Volunteers often "
            "disagree when a feature is faint, small or unclear, so the five are often split. ")

ASKED_SF = ("They were asked whether the galaxy is simply smooth, shows features or a disk, or is a star or "
            "artifact. ")

SCALE_ONE = ("\nReply with one digit from 0 to 5 and nothing else: how many of the five volunteers would give this "
             "answer. 0 means none of them (0%), 1 means 20%, 2 means 40%, 3 means 60%, 4 means 80%, 5 means all "
             "five (100%).")

SCALE_SPLIT = ("\nReply with one digit from 0 to 5 and nothing else: how many of the five volunteers would answer "
               "yes, edge-on; the others answer no. 0 means none of them (0%), 1 means 20%, 2 means 40%, 3 means "
               "60%, 4 means 80%, 5 means all five (100%).")

START = {
    "smooth": PREAMBLE + ASKED_SF + "How many of the five would answer 'smooth': a featureless, fuzzy round or oval "
                                    "glow fading out evenly from a bright centre, with no disk, arms, bar or clumps?",
    "featured": PREAMBLE + ASKED_SF + "How many of the five would answer 'features or disk': spiral arms, a bar, a "
                                      "flat disk (perhaps seen edge-on as a thin streak), clumps, a ring or a dust "
                                      "lane can be seen?",
    "artifact": PREAMBLE + ASKED_SF + "How many of the five would answer 'star or artifact': not a galaxy at all, "
                                      "but a star with spikes, a satellite trail or a broken image?",
    "edge": PREAMBLE + "They were asked: could this be a disk viewed exactly edge-on, a thin streak, needle or narrow "
                       "lens shape seen from the side?",
}

TAILS = {"smooth": SCALE_ONE, "featured": SCALE_ONE, "artifact": SCALE_ONE, "edge": SCALE_SPLIT}

MEANING = {
    "smooth": "Question smooth-or-featured, answer 'smooth'. The reply is a digit 0-5, how many of five volunteers "
              "give this answer. Its expected value over the digit probabilities is divided by the sum of the "
              "three smooth-or-featured answers' expected values.",
    "featured": "Question smooth-or-featured, answer 'featured-or-disk'. The reply is a digit 0-5, how many of five "
                "volunteers give this answer. Its expected value is divided by the sum over the three answers.",
    "artifact": "Question smooth-or-featured, answer 'artifact' (star or bad image). The reply is a digit 0-5, how "
                "many of five volunteers give this answer. Its expected value is divided by the sum over the three "
                "answers.",
    "edge": "Question disk-edge-on. The reply is a digit 0-5, how many of five volunteers answer 'yes, edge-on' (the "
            "rest answer 'no'). The expected split over the digit probabilities gives both values.",
}


def complete(key, text):
    text = str(text or "").strip()
    tail = TAILS[key]
    if tail.strip() not in text:
        text = text + tail
    return text


def make(key):
    return dspy.Predict(api.GalaxyVotes.with_instructions(complete(key, START[key])))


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
        return [api.NO_VALUE, api.NO_VALUE]
    return [named / total, other / total]


def share(predictor, image):
    return split(api.ask_probabilities(predictor, image, DIGITS, max_tokens=1))[0]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.smooth = make("smooth")
        self.featured = make("featured")
        self.artifact = make("artifact")
        self.edge = make("edge")

    def forward(self, image):
        sf = [share(self.smooth, image), share(self.featured, image), share(self.artifact, image)]
        edge = split(api.ask_probabilities(self.edge, image, DIGITS, max_tokens=1))
        vals = api.values({SF: sf, EDGE: edge})
        return api.result(api.clip(api.normalise(vals)))


class Rewrite(dspy.Signature):
    """You write the instruction for a small vision-language model (about 2 billion parameters). It looks at one
    SDSS galaxy image and replies with one digit from 0 to 5: how many of five imagined Galaxy Zoo volunteers would
    give one answer, as explained in 'meaning'. The expected digit over the model's probabilities is read as the
    share of volunteers who chose that answer. A good instruction makes that expected count follow how volunteers
    really split. The count should be high where nearly all volunteers agree on the answer, low where nearly none
    choose it, and in between where the galaxy is faint, small or ambiguous. Say concretely what the answer looks
    like in a small, blurry survey image, and which galaxies are borderline. You see the current instruction and
    some of the model's replies, with the scoring feedback and the volunteers' true percentages. Write an improved
    instruction, short and concrete, still about the same answer and still asking how many of five volunteers
    would give it. Do not add the reply line; it is appended automatically."""

    meaning: str = dspy.InputField(desc="what the digit stands for and how it is read")
    current_instruction: str = dspy.InputField()
    examples: str = dspy.InputField(desc="the model's replies with feedback and the volunteers' true percentages")
    new_instruction: str = dspy.OutputField(desc="the complete new instruction text and nothing else")


def describe(i, item):
    outputs = item.get("Generated Outputs", "") if isinstance(item, dict) else ""
    if isinstance(outputs, dict):
        outputs = "\n".join(str(v) for v in outputs.values())
    feedback = item.get("Feedback", "") if isinstance(item, dict) else ""
    return ("Example " + str(i + 1) + "\nModel reply:\n" + str(outputs)[:400]
            + "\nFeedback:\n" + str(feedback)[:1500])


def component_of(name):
    for key in sorted(START, key=len, reverse=True):
        if key in str(name):
            return key
    return None


class TextProposer:
    def __init__(self):
        self.rewrite = dspy.Predict(Rewrite)

    def __call__(self, candidate, reflective_dataset, components_to_update):
        out = {}
        for name in components_to_update:
            key = component_of(name)
            if key is None:
                out[name] = candidate[name]
                continue
            items = list(reflective_dataset.get(name, []))[:6]
            shown = "\n\n".join(describe(i, it) for i, it in enumerate(items))
            try:
                with dspy.context(lm=api.proposer_lm(), adapter=dspy.ChatAdapter()):
                    r = self.rewrite(meaning=MEANING[key], current_instruction=candidate[name], examples=shown)
                text = str(getattr(r, "new_instruction", "") or "").strip()
            except Exception:
                text = ""
            out[name] = complete(key, text) if text and len(text) < 4000 else candidate[name]
        return out


def feedback_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    m = api.metric(gold, pred, trace, pred_name, pred_trace)
    score = getattr(m, "score", None)
    score = float(m) if score is None else float(score)
    fb = str(getattr(m, "feedback", "") or "")
    fb = fb + "\nThe volunteers' true percentages:\n" + str(gold.answer)
    return dspy.Prediction(score=score, feedback=fb)


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(7).shuffle(pool)
    n_held = min(32, max(4, len(pool) // 3))
    held, rest = pool[:n_held], pool[n_held:]
    if not rest:
        return program
    best = program
    proposer = TextProposer()
    rnd = 0
    while api.time_left() > 120:
        extra = 120 if api.time_left() > 400 else 40
        chosen = random.Random(100 + rnd).sample(rest, min(60, len(rest)))
        try:
            gepa = dspy.GEPA(metric=feedback_metric, max_metric_calls=n_held + extra,
                             reflection_lm=api.proposer_lm(), instruction_proposer=proposer,
                             reflection_minibatch_size=6, num_threads=16, track_stats=False)
            best = gepa.compile(best, trainset=chosen, valset=held)
            api.handover(best)
        except Exception:
            break
        rnd += 1
    return best
