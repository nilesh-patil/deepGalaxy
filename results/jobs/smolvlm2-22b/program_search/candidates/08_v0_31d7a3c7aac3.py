"""Three one-token calls per galaxy, each a lettered multiple choice: smooth-or-featured, how-rounded and
disk-edge-on, the first question and its two immediate follow-ups. The fractions are the model's probabilities
of the answer letters, divided by their sum. The other questions are left without a value.

dspy.GEPA rewrites the three instructions on the program pool, with a text-only proposer. The proposer sees the
current instruction, the model's letter replies, the metric feedback and the volunteers' true percentages, never
the images. It is asked to make the model's uncertainty over the letters follow how volunteers split their
votes. The answer options and the reply line are appended to every rewritten instruction, so the readout cannot
break. GEPA runs in short rounds on fresh pool galaxies and judges each round on the same held-out pool galaxies.
The best program is handed over after every round."""

import random

import dspy

from search import program_api as api

IDEA = ("GEPA (text-only proposer, true percentages in the feedback) rewrites the instructions of three one-token "
        "letter-probability calls (smooth-or-featured, how-rounded, disk-edge-on); handover after every round.")

LETTERS = "ABCDEFGHIJ"

ASKED_QUESTIONS = ("smooth-or-featured", "how-rounded", "disk-edge-on")

START = {
    "smooth-or-featured": "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers "
                          "were asked: is the galaxy simply smooth and rounded with no sign of a disk, does it show "
                          "features or a disk, or is it a star or an image artifact?",
    "how-rounded": "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were "
                   "asked: how rounded is the galaxy - completely round, in between, or cigar-shaped?",
    "disk-edge-on": "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were "
                    "asked: could this be a disk viewed exactly edge-on (a thin streak or lens shape seen from the "
                    "side)?",
}


def options_block(question):
    return "\n".join(LETTERS[i] + ") " + a for i, a in enumerate(api.QUESTIONS[question]))


def tail(question):
    return ("\nThe possible answers were:\n" + options_block(question) + "\n"
            "Which answer would a volunteer most likely choose for this galaxy? "
            "Reply with the letter of that answer only.")


def complete(question, text):
    text = str(text or "").strip()
    if options_block(question) not in text:
        text = text + "\n" + tail(question)
    return text


def read(probs, letter):
    if not isinstance(probs, dict):
        return api.NO_VALUE
    v = probs.get(letter)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return api.NO_VALUE


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(complete(q, START[q])))
                    for q in ASKED_QUESTIONS}

    def forward(self, image):
        found = {}
        for q in ASKED_QUESTIONS:
            letters = [LETTERS[i] for i in range(len(api.QUESTIONS[q]))]
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=1)
            found[q] = [read(probs, letter) for letter in letters]
        return api.result(api.clip(api.normalise(api.values(found))))


class Rewrite(dspy.Signature):
    """You write the instruction for a small vision-language model (about 2 billion parameters). It looks at one
    SDSS galaxy image and answers one Galaxy Zoo question with a single letter. The probabilities it gives the
    answer letters are read as the share of volunteers who chose each answer. A good instruction makes the
    model's uncertainty follow how volunteers split their votes: say concretely what each answer looks like in a
    small, blurry survey image, and which kinds of galaxy are ambiguous. You see the current instruction, some of
    the model's replies with the scoring feedback and the volunteers' true percentages. Write an improved
    instruction, short and concrete. Do not list the answer options or the reply format; they are appended
    automatically."""

    question: str = dspy.InputField(desc="the Galaxy Zoo question this instruction is for, with its answers")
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


def question_of(name):
    for q in sorted(ASKED_QUESTIONS, key=len, reverse=True):
        if q in name:
            return q
    return None


class TextProposer:
    def __init__(self):
        self.rewrite = dspy.Predict(Rewrite)

    def __call__(self, candidate, reflective_dataset, components_to_update):
        out = {}
        for name in components_to_update:
            q = question_of(name)
            if q is None:
                out[name] = candidate[name]
                continue
            items = list(reflective_dataset.get(name, []))[:6]
            shown = "\n\n".join(describe(i, it) for i, it in enumerate(items))
            asked = q + " (answers: " + ", ".join(api.QUESTIONS[q]) + ")"
            with dspy.context(lm=api.proposer_lm(), adapter=dspy.ChatAdapter()):
                r = self.rewrite(question=asked, current_instruction=candidate[name], examples=shown)
            text = str(getattr(r, "new_instruction", "") or "").strip()
            out[name] = complete(q, text) if text else candidate[name]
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
