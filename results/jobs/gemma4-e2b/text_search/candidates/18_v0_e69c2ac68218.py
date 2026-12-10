"""One pair of calls per question, walking the question tree. Both calls ask which answer one randomly picked
volunteer clicked. One call lists the answers as letters in api.QUESTIONS order, the other in reversed order. Each
call's letter probabilities (expected value over answer tokens) are mapped back to the answers and divided by
their sum. The two readings are averaged place by place (api.mean), divided by their sum per question and clipped.

Why: the best run (0.2561) still has a constant-answer score (0.2829) above the mean baseline (0.279), so its
per-answer means are off, the sign of an undertrained adapter. Every gain so far came from learning more in the 20
minutes. This file keeps the program and the speed settings (256 px, no checkpointing, attention LoRA, effective
batch 8) and raises the lr to 8e-4, with a 40-step warmup so the start stays stable. The two orders get antithetic
draws (u and u + 1/2) instead of independent ones, so each pair of targets is closer to the vote shares and
the gradient is less noisy."""

import re

import dspy

from search import program_api as api

IDEA = "Forward+reversed letter-order tree walk with antithetic volunteer draws; faster learner (attention LoRA lr 8e-4, warmup 40) at 256 px."

LETTERS = "ABCDEFGHIJ"

DESCRIBE = {
    "smooth-or-featured": "smooth, featured/disk, or star/artifact?",
    "disk-edge-on": "edge-on disk?",
    "has-spiral-arms": "spiral arms?",
    "bar": "central bar?",
    "bulge-size": "bulge prominence?",
    "how-rounded": "how rounded?",
    "bulge-shape": "bulge shape?",
    "spiral-winding": "arm winding?",
    "spiral-arm-count": "number of arms?",
    "something-odd": "anything odd?",
}

QUESTION_MARK = re.compile(r"Question ([a-z][a-z0-9-]*):")
LISTED = re.compile(r"^([A-J]) = (\S+)\s*$", re.MULTILINE)


def order_of(question, reverse):
    idx = list(range(len(api.QUESTIONS[question])))
    return idx[::-1] if reverse else idx


def instructions(question, reverse):
    answers = api.QUESTIONS[question]
    listed = "\n".join(f"{LETTERS[pos]} = {answers[i]}" for pos, i in enumerate(order_of(question, reverse)))
    return ("Galaxy Zoo galaxy. One random volunteer's answer:\n"
            f"Question {question}: {DESCRIBE.get(question, question)}\n" + listed + "\nLetter only.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.fwd = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, False))) for q in api.QUESTIONS}
        self.rev = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, True))) for q in api.QUESTIONS}

    def read(self, predictor, question, reverse, image):
        k = len(api.QUESTIONS[question])
        out = [api.NO_VALUE] * k
        try:
            probs = api.ask_probabilities(predictor, image, [LETTERS[i] for i in range(k)], max_tokens=2)
        except Exception:
            return out
        if not isinstance(probs, dict):
            return out
        for pos, i in enumerate(order_of(question, reverse)):
            p = probs.get(LETTERS[pos])
            if isinstance(p, (int, float)) and not isinstance(p, bool):
                out[i] = float(p)
        return out

    def both(self, question, image):
        readings = []
        for predictor, reverse in ((self.fwd[question], False), (self.rev[question], True)):
            vals = self.read(predictor, question, reverse, image)
            readings.append(api.normalise(api.values({question: vals})))
        return api.mean(readings)[api.question_slice(question)]

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = self.both(q, image)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


CONFIG = {'image_size': 256, 'lora_rank': 16, 'lora_layers': 'attn', 'train_vision': False, 'lr': 0.0008,
          'batch_size': 2, 'grad_accum': 4, 'grad_checkpoint': False, 'augment': 'flip_rot90', 'warmup_steps': 40}


def fnv(text):
    h = 2166136261
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 16777619) % 4294967296
    return h


def shares(question, fractions):
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """Every request asks about one question (named in the line 'Question <name>:'). Its answers are listed as lines
    '<letter> = <answer>', in forward or reversed order, and the reply is one letter. The letter is the one listed for
    the answer at position u in the galaxy's vote shares for that question (answers in api.QUESTIONS order,
    cumulative shares). u in (0, 1) is a fixed FNV-1a hash of the question name and the galaxy's 30 fractions
    written to four decimals. For the reversed listing u is shifted by one half (wrapping round), so the two orders
    get antithetic draws. A question nobody was asked for this galaxy (its fractions are None) uses equal shares:
    the answer is the one u falls on with every answer equally wide, written as its listed letter."""
    text = request_text or ""
    m = QUESTION_MARK.search(text)
    question = m.group(1) if m and m.group(1) in api.QUESTIONS else api.FIRST_QUESTION
    answers = api.QUESTIONS[question]
    listing = {}
    for letter, answer in LISTED.findall(text):
        if answer in answers and answer not in listing:
            listing[answer] = letter
    listed = [a for a, _ in sorted(listing.items(), key=lambda kv: kv[1])]
    reverse = len(answers) > 1 and listed == list(answers)[::-1]
    key = question + "|" + ",".join("-" if v is None else f"{v:.4f}" for v in fractions)
    u = (fnv(key) + 0.5) / 4294967296
    if reverse:
        u = (u + 0.5) % 1.0
    cumulative = 0.0
    picked = len(answers) - 1
    for i, s in enumerate(shares(question, fractions)):
        cumulative += s
        if u < cumulative:
            picked = i
            break
    return listing.get(answers[picked], LETTERS[picked])
