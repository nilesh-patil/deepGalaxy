"""Four one-token Yes/No calls per galaxy. There is one call per smooth-or-featured answer: is it smooth, does it
show features or a disk, is it a star or artifact. Their P(Yes) values are divided by their sum. One more call
asks whether the galaxy is a disk seen edge-on; its P(Yes) and P(No) are divided by their sum. The other
questions are left without a value.

dspy.GEPA rewrites the four instructions on the program pool with a text-only proposer. The proposer sees the
current instruction, what "Yes" stands for, the model's replies, the metric feedback and the volunteers' true
percentages. It never sees the images. It is asked to make the model's confidence in "Yes" follow how volunteers
split. The Yes/No reply line is appended to every rewritten instruction, so the readout cannot break. The
unoptimised program is handed over first. GEPA then runs in short rounds on fresh pool galaxies, judged on the
same held-out pool galaxies, with a handover after every round."""

import random

import dspy

from search import program_api as api

IDEA = ("GEPA (text-only proposer, true percentages in the feedback) rewrites the instructions of four one-token "
        "Yes/No calls: P(Yes) per smooth-or-featured answer divided by their sum, plus disk-edge-on Yes/No; "
        "handover after every round.")

YES_NO = ["Yes", "No"]

TAIL = "\nAnswer with one word: Yes or No."

PREAMBLE = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as Galaxy Zoo volunteers saw it: "
            "small and a little blurry, centred in the frame. ")

START = {
    "smooth": PREAMBLE + "Look at the object in the centre. Is it simply a smooth galaxy: a featureless, fuzzy "
                         "round or oval glow that fades out evenly from a bright centre, with no disk, spiral arms, "
                         "bar, clumps, ring or dust lane?",
    "featured": PREAMBLE + "Look at the object in the centre. Does this galaxy show any features or a disk: "
                           "spiral arms, a bar, a flat disk (perhaps seen edge-on as a thin streak), clumps, a "
                           "ring or a dark dust lane?",
    "artifact": PREAMBLE + "Look at the object in the centre. Is it not a galaxy at all: a bright star with "
                           "spikes, a satellite or meteor trail, or a broken, striped or wrongly coloured image?",
    "edge": PREAMBLE + "Look at the galaxy in the centre. Is it a flat disk seen exactly edge-on: a thin streak, "
                       "needle or narrow lens shape seen from the side?",
}

MEANING = {
    "smooth": "Galaxy Zoo question smooth-or-featured; 'Yes' stands for the answer 'smooth'. Its P(Yes) is divided "
              "by the sum of the P(Yes) of the three answers smooth, featured-or-disk and artifact.",
    "featured": "Galaxy Zoo question smooth-or-featured; 'Yes' stands for the answer 'featured-or-disk'. Its P(Yes) "
                "is divided by the sum of the P(Yes) of the three answers smooth, featured-or-disk and artifact.",
    "artifact": "Galaxy Zoo question smooth-or-featured; 'Yes' stands for the answer 'artifact' (star or bad "
                "image). Its P(Yes) is divided by the sum of the P(Yes) of the three answers.",
    "edge": "Galaxy Zoo question disk-edge-on; P(Yes) is the share answering 'yes, edge-on' and P(No) the share "
            "answering 'no'.",
}


def complete(text):
    text = str(text or "").strip()
    if TAIL.strip() not in text:
        text = text + TAIL
    return text


def make(name):
    return dspy.Predict(api.GalaxyVotes.with_instructions(complete(START[name])))


def read(probs, token):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    v = probs.get(token)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return api.NO_VALUE


def yes(predictor, image):
    return read(api.ask_probabilities(predictor, image, YES_NO, max_tokens=1), "Yes")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.smooth = make("smooth")
        self.featured = make("featured")
        self.artifact = make("artifact")
        self.edge = make("edge")

    def forward(self, image):
        sf = [yes(self.smooth, image), yes(self.featured, image), yes(self.artifact, image)]
        probs = api.ask_probabilities(self.edge, image, YES_NO, max_tokens=1)
        edge = [read(probs, "Yes"), read(probs, "No")]
        vals = api.values({"smooth-or-featured": sf, "disk-edge-on": edge})
        return api.result(api.clip(api.normalise(vals)))


class Rewrite(dspy.Signature):
    """You write the instruction for a small vision-language model (about 2 billion parameters). It looks at one
    SDSS galaxy image and answers one Yes/No question with a single word. Its probability of 'Yes' is read as the
    share of Galaxy Zoo volunteers who chose one answer, as explained in 'meaning'. A good instruction makes the
    model's confidence in 'Yes' follow how volunteers split their votes. It is confident where nearly all
    volunteers agree and hesitant where the galaxy is faint, small or ambiguous. Describe concretely what the
    answer looks like in a small, blurry survey image, and which galaxies are borderline. You see the current
    instruction and some of the model's replies, with the scoring feedback and the volunteers' true percentages.
    Write an improved instruction, short and concrete, still asking a question to be answered Yes or No about
    the same answer. Do not add the reply line; it is appended automatically."""

    meaning: str = dspy.InputField(desc="what 'Yes' stands for and how its probability is read")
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
            out[name] = complete(text) if text else candidate[name]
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
