"""The stage-d single call: the image, one instruction, the ten-line reply, and the standard parser. dspy.GEPA
rewrites the instruction on the program pool.

Every earlier full-coverage program collapsed to a constant, and that constant scored worse than the mean answer
(0.31 against 0.28). So the main gain left for one small model is the level of its numbers. The text-only
proposer sees the current instruction, the model's replies, the metric feedback and the volunteers' true
percentages. It also sees the true percentages of further pool galaxies (text only, never images). It is asked
to write into the instruction, question by question, how volunteers usually split, and which clear visible cues
move each split.

The ten-line format is appended to every rewritten text, so the standard parser keeps reading it. GEPA runs in
short rounds on fresh pool galaxies, judged on the same held-out pool galaxies, with a handover after every
round."""

import random

import dspy

from search import program_api as api

IDEA = ("GEPA rewrites the stored ten-line single-call instruction with a level-aware text-only proposer (replies, "
        "feedback, true percentages and further pool galaxies' true splits) that writes how volunteers usually "
        "split per question; handover after every round.")

END = ("\n\nReply with exactly these ten lines and nothing else, each N a whole number from 0 to 100, the numbers "
       "on each line adding up to 100:\n")


def format_block():
    return "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)


def complete(text):
    text = str(text or "").strip()
    if any(api.FORMAT_LINES[q] not in text for q in api.QUESTIONS):
        text = text + END + format_block()
    return text


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt() or api.SEED_INSTRUCTIONS
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))

    def forward(self, image):
        return api.result(api.clip(api.normalise(api.clip(api.parse(api.ask(self.predict, image))))))


class Rewrite(dspy.Signature):
    """You write the instruction for a small vision-language model (about 2 billion parameters). It looks at one
    SDSS galaxy image and writes, for ten Galaxy Zoo questions, the percentage of volunteers who chose each answer,
    in a fixed ten-line format. Percentages for a later question are among the volunteers who were asked that
    question. The numbers are scored by RMSE against the volunteers' true percentages. A model this small cannot
    tell galaxies apart well. It tends to write the same numbers for every galaxy, often extreme ones (0, 50, 100)
    that are far from real splits. So the most useful thing the instruction can do is put its numbers at the
    levels volunteers actually give. Study the true percentages, both in the examples with the model's replies and
    in the further volunteer splits. Then write an improved instruction that does two things. (1) It tells the
    model, question by question, the usual range of percentages volunteers give each answer, as you infer it from
    what you are shown. (2) It names a few clear visible cues that should move each split away from that usual
    range. Keep it plain and compact, at most about 350 words. End by asking for exactly the given ten-line reply
    format, unchanged, with nothing else in the reply."""

    current_instruction: str = dspy.InputField()
    reply_format: str = dspy.InputField(desc="the ten-line reply format the instruction must ask for, unchanged")
    examples: str = dspy.InputField(desc="the model's replies with feedback and the volunteers' true percentages")
    volunteer_splits: str = dspy.InputField(desc="the volunteers' true percentages for further galaxies")
    new_instruction: str = dspy.OutputField(desc="the complete new instruction text and nothing else")


def describe(i, item):
    outputs = item.get("Generated Outputs", "") if isinstance(item, dict) else ""
    if isinstance(outputs, dict):
        outputs = "\n".join(str(v) for v in outputs.values())
    feedback = item.get("Feedback", "") if isinstance(item, dict) else ""
    return ("Example " + str(i + 1) + "\nModel reply:\n" + str(outputs)[:1200]
            + "\nFeedback:\n" + str(feedback)[:1500])


class TextProposer:
    def __init__(self, splits):
        self.rewrite = dspy.Predict(Rewrite)
        self.splits = list(splits)
        self.rng = random.Random(31)

    def __call__(self, candidate, reflective_dataset, components_to_update):
        out = {}
        for name in components_to_update:
            current = str(candidate[name])
            items = list(reflective_dataset.get(name, []))[:8]
            shown = "\n\n".join(describe(i, it) for i, it in enumerate(items))
            more = self.rng.sample(self.splits, min(16, len(self.splits))) if self.splits else []
            extra = "\n\n".join("Galaxy " + str(i + 1) + ":\n" + s for i, s in enumerate(more))
            try:
                with dspy.context(lm=api.proposer_lm(), adapter=dspy.ChatAdapter()):
                    r = self.rewrite(current_instruction=current, reply_format=format_block(), examples=shown,
                                     volunteer_splits=extra)
                text = str(getattr(r, "new_instruction", "") or "").strip()
            except Exception:
                text = ""
            if not text or len(text) > 6000:
                out[name] = current
            else:
                out[name] = complete(text)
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
    splits = []
    for ex in rest:
        try:
            a = str(ex.answer or "").strip()
        except (AttributeError, KeyError):
            a = ""
        if a:
            splits.append(a)
    best = program
    proposer = TextProposer(splits)
    rnd = 0
    while api.time_left() > 120:
        extra = 60 if api.time_left() > 400 else 24
        train = random.Random(100 + rnd).sample(rest, min(40, len(rest)))
        try:
            gepa = dspy.GEPA(metric=feedback_metric, max_metric_calls=n_val + extra,
                             reflection_lm=api.proposer_lm(), instruction_proposer=proposer,
                             reflection_minibatch_size=6, num_threads=16, track_stats=False)
            best = gepa.compile(best, trainset=train, valset=valset)
            api.handover(best)
        except Exception:
            break
        rnd += 1
    return best


# --- added for variant B (by hand, before the search; nothing above this line changed) ---------------------------
import random as _b_random
import re as _b_re

# The config of the text-route round the model's stage b adapter came from (the config of round 1 of the config search (stage b's round); fields of variant B only).
CONFIG = {'image_size': None, 'processor_kwargs': {'size': {'longest_edge': 768}}, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0002, 'batch_size': 4, 'grad_accum': 2, 'grad_checkpoint': False, 'augment': 'flip_rot90', 'warmup_steps': 20, 'weight_decay': 0.0, 'seed': 0}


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


def target_reply(request_text, fractions):
    """Every request of this program asks for the ten-line reply, so the target is always the ten lines
    "<question>: <answer>=N ..." in the order of the questions, N the volunteers' percentage rounded to a whole
    number. A question nobody was asked for this galaxy (its fractions are None) gets equal shares (100 split
    evenly, rounded)."""
    return _b_ten_lines(fractions)
