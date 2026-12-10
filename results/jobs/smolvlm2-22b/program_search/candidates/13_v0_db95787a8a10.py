"""One request per galaxy: the image, then one instruction, then a short reply. The reply has one numbered line
per question with that question's percentages in a fixed order, about a third of the tokens of the named
ten-line format. A dedicated parser reads it, falling back to the standard parser for any line written in the
named form. Percentages become fractions, each question is divided by its sum, and values are clipped.

The instruction's free text is rewritten by dspy.GEPA on the program pool. A text-only proposer sees the current
text, the model's replies, the metric feedback and the volunteers' true percentages. Earlier candidates collapsed
to a constant, and their constant sat far from how volunteers really split (0.31 against 0.28 for the mean
answer). So the proposer is asked to write into the instruction how volunteers usually split on each question,
inferred from the true percentages it is shown, and which visible cues move each split. The question list and
the reply format are appended to every rewritten text, so the readout cannot break. GEPA runs in short rounds on
fresh pool galaxies. Each round is judged on the same held-out pool galaxies, and the best program is handed over
after every round."""

import random
import re

import dspy

from search import program_api as api

IDEA = ("GEPA rewrites the instruction of a short numbered-line single call; the proposer is told to write, from "
        "the true percentages it sees, how volunteers usually split per question; handover after every round.")

ORDER = tuple(api.QUESTIONS)
LINE = re.compile(r"^\s*[*#]*\s*(?:[Qq](?:uestion)?\s*)?(\d+)\s*[:.)\-]\s*(.*)$")
NUMBER = re.compile(r"\d+(?:\.\d+)?")

BASE = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as Galaxy Zoo volunteers saw it: small "
        "and a little blurry, centred in the frame. Volunteers answered a tree of questions about it. The first "
        "question was asked of everyone, and each later question only of the volunteers whose earlier answers led "
        "to it. For every question below, estimate what percentage of the volunteers who were asked it chose each "
        "answer. Give a split for every question, even one that only a few volunteers would reach. Volunteers often "
        "disagree when a feature is faint, small or ambiguous, so the percentages are rarely exactly 0, 50 or 100.")


def rows():
    return "\n".join(str(i) + ". " + q + " - answers in this order: " + ", ".join(api.QUESTIONS[q])
                     for i, q in enumerate(ORDER, 1))


def tail():
    first = " ".join("N" for a in api.QUESTIONS[ORDER[0]])
    return ("Reply with exactly " + str(len(ORDER)) + " lines and nothing else. Line n starts with the question "
            "number n and a colon, then the percentages of that question's answers in the order listed, whole "
            "numbers separated by single spaces, adding up to 100. The first line has the form: 1: " + first)


FIXED = "\n\nThe questions:\n" + rows() + "\n\n" + tail()


def learned_part(text):
    text = str(text or "")
    if FIXED in text:
        text = text.split(FIXED)[0]
    if "\nThe questions:" in text:
        text = text.split("\nThe questions:")[0]
    return text.strip()


def read_compact(text):
    found = {}
    for line in str(text or "").splitlines():
        m = LINE.match(line)
        if not m:
            continue
        i = int(m.group(1))
        if not 1 <= i <= len(ORDER):
            continue
        q = ORDER[i - 1]
        if q in found:
            continue
        rest = m.group(2)
        k = len(api.QUESTIONS[q])
        if "=" in rest:
            vals = api.parse_question(rest, q)
            if all(v is not None for v in vals):
                found[q] = vals
            continue
        nums = NUMBER.findall(rest)
        if len(nums) == k:
            found[q] = [float(n) / 100.0 for n in nums]
    return found


def read(text):
    found = read_compact(text)
    vals = list(api.values(found))
    if len(found) < len(ORDER):
        ten = list(api.parse(text))
        for q in ORDER:
            if q not in found:
                s = api.question_slice(q)
                vals[s] = ten[s]
    return api.clip(api.normalise(vals))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(BASE + FIXED))

    def forward(self, image):
        return api.result(read(api.ask(self.predict, image)))


class Rewrite(dspy.Signature):
    """You write the instruction for a small vision-language model (about 2 billion parameters). It looks at one
    SDSS galaxy image and writes, for each of ten Galaxy Zoo questions, the percentage of volunteers who chose each
    answer. Its numbers are scored by RMSE against the volunteers' true percentages. Small models tend to write the
    same extreme numbers (0, 50, 100) for every galaxy, far from how volunteers really split. Study the true
    percentages in the examples and write an improved instruction that does two things. First, it tells the model
    in plain words and rough ranges how volunteers usually split on each question, as you infer it from the
    examples: which answers are rare, which are common, and how much volunteers usually disagree. This puts its
    numbers at realistic levels. Second, it says concretely which visible cues should move each split up or down.
    Keep it short and plain for a small model. Do not list the questions or write the reply format; both are
    appended automatically."""

    current_instruction: str = dspy.InputField()
    questions: str = dspy.InputField(desc="the ten questions and their answers, in reply order")
    examples: str = dspy.InputField(desc="the model's replies with feedback and the volunteers' true percentages")
    new_instruction: str = dspy.OutputField(desc="the complete new instruction text and nothing else")


def describe(i, item):
    outputs = item.get("Generated Outputs", "") if isinstance(item, dict) else ""
    if isinstance(outputs, dict):
        outputs = "\n".join(str(v) for v in outputs.values())
    feedback = item.get("Feedback", "") if isinstance(item, dict) else ""
    return ("Example " + str(i + 1) + "\nModel reply:\n" + str(outputs)[:900]
            + "\nFeedback:\n" + str(feedback)[:1500])


class TextProposer:
    def __init__(self):
        self.rewrite = dspy.Predict(Rewrite)

    def __call__(self, candidate, reflective_dataset, components_to_update):
        out = {}
        for name in components_to_update:
            current = str(candidate[name])
            items = list(reflective_dataset.get(name, []))[:8]
            shown = "\n\n".join(describe(i, it) for i, it in enumerate(items))
            try:
                with dspy.context(lm=api.proposer_lm(), adapter=dspy.ChatAdapter()):
                    r = self.rewrite(current_instruction=learned_part(current), questions=rows(), examples=shown)
                text = learned_part(getattr(r, "new_instruction", "") or "")
            except Exception:
                text = ""
            out[name] = text + FIXED if text else current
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
        extra = 64 if api.time_left() > 400 else 24
        chosen = random.Random(100 + rnd).sample(rest, min(48, len(rest)))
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
