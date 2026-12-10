"""The stage-d single call (the image, then one instruction, the ten-line reply, the standard parser). Its
instruction is rewritten by dspy.GEPA on the program pool.

The reflection step uses a text-only instruction proposer. It sees the current instruction, the model's replies,
the metric's feedback and the volunteers' percentages, but never the image data, which would overflow the
proposer's context. GEPA runs in short rounds on fresh pool galaxies. Each round starts from the best program so
far and is judged on the same held-out pool galaxies. The best program is handed over after every round, so the
clock can stop the step at any time."""

import random

import dspy

from search import program_api as api

IDEA = ("GEPA rewrites the single-call instruction (from the stored stage-d prompt) in short rounds with a text-only "
        "proposer fed the replies, the metric feedback and the true percentages; handover after every round.")


def format_block():
    return "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)


def complete(text):
    if any(api.FORMAT_LINES[q] not in text for q in api.QUESTIONS):
        text = (text.rstrip() + "\n\nAnswer with exactly these ten lines, each N a whole number from 0 to 100, "
                "the numbers on each line adding up to 100:\n" + format_block())
    return text


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.parse(api.ask(self.predict, image)))


class Rewrite(dspy.Signature):
    """You write the instruction for a small vision-language model (about 2 billion parameters). The model looks at
    one SDSS galaxy image and must estimate, for ten Galaxy Zoo questions, the percentage of volunteers who chose
    each answer. You are shown the current instruction and some of the model's replies, each with the volunteers'
    true percentages and the errors. Write an improved instruction so that the replies come closer to the
    volunteers' percentages. Keep it concrete and short enough for a small model. Describe what each answer looks
    like in an image, and say that volunteers often split their votes when a feature is faint, small or ambiguous.
    The instruction must end by asking for exactly the given ten-line reply format, unchanged."""

    current_instruction: str = dspy.InputField()
    reply_format: str = dspy.InputField(desc="the ten-line reply format the instruction must ask for, unchanged")
    examples: str = dspy.InputField(desc="the model's replies with the volunteers' true percentages and the errors")
    new_instruction: str = dspy.OutputField(desc="the complete new instruction text and nothing else")


def describe(i, item):
    outputs = item.get("Generated Outputs", "") if isinstance(item, dict) else ""
    if isinstance(outputs, dict):
        outputs = "\n".join(str(v) for v in outputs.values())
    feedback = item.get("Feedback", "") if isinstance(item, dict) else ""
    return ("Example " + str(i + 1) + "\nModel reply:\n" + str(outputs)[:1500]
            + "\nFeedback:\n" + str(feedback)[:1500])


class TextProposer:
    def __init__(self):
        self.rewrite = dspy.Predict(Rewrite)

    def __call__(self, candidate, reflective_dataset, components_to_update):
        out = {}
        for name in components_to_update:
            items = list(reflective_dataset.get(name, []))[:6]
            shown = "\n\n".join(describe(i, it) for i, it in enumerate(items))
            with dspy.context(lm=api.proposer_lm(), adapter=dspy.ChatAdapter()):
                r = self.rewrite(current_instruction=candidate[name], reply_format=format_block(), examples=shown)
            text = str(getattr(r, "new_instruction", "") or "").strip()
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
    n_val = min(24, max(4, len(pool) // 3))
    valset, rest = pool[:n_val], pool[n_val:]
    if not rest:
        return program
    best = program
    proposer = TextProposer()
    rnd = 0
    while api.time_left() > 120:
        extra = 60 if api.time_left() > 400 else 24
        train = random.Random(100 + rnd).sample(rest, min(40, len(rest)))
        try:
            gepa = dspy.GEPA(metric=feedback_metric, max_metric_calls=n_val + extra,
                             reflection_lm=api.proposer_lm(), instruction_proposer=proposer,
                             reflection_minibatch_size=4, num_threads=16, track_stats=False)
            best = gepa.compile(best, trainset=train, valset=valset)
            api.handover(best)
        except Exception:
            break
        rnd += 1
    return best
