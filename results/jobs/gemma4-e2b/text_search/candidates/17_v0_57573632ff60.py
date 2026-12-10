"""Two calls per question, all ten questions on every galaxy (no walk), 20 calls per galaxy as in the best run
(which visited every question anyway). Both calls ask which answer one randomly picked volunteer clicked. One call
lists the answers as letters in api.QUESTIONS order, the other in reversed order. Each call's letter probabilities
(expected value over answer tokens) are mapped back to the answers and divided by their sum. The two readings are
averaged place by place (api.mean), then divided by their sum per question and clipped.

Why: in training, the walk follows only the sampled volunteers' branches. That trains the deep questions mostly on
galaxies with a large parent share, yet they are scored on every galaxy where anyone was asked. The all-ten run
fixed that mix but filled the questions nobody was asked with draws from equal shares, which is pure label noise.
Here every request also lists 'N = nobody was asked', and the target for an unasked question is N. The letters
A.. are then trained only where volunteers really answered. N is never read: only the answer letters are read,
then divided by their sum. The two orders get antithetic draws (u and u + 1/2), so each pair of targets is closer
to the vote shares than two independent draws. The config is the best run's (256 px, no checkpointing, attention
LoRA, lr 6e-4)."""

import re

import dspy

from search import program_api as api

IDEA = "All ten questions in forward+reversed letter order (20 calls), 'N = nobody was asked' as the target for unasked questions, antithetic draws; fast 256 px config."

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
NOT_ASKED = "N"


def order_of(question, reverse):
    idx = list(range(len(api.QUESTIONS[question])))
    return idx[::-1] if reverse else idx


def instructions(question, reverse):
    answers = api.QUESTIONS[question]
    listed = "\n".join(f"{LETTERS[pos]} = {answers[i]}" for pos, i in enumerate(order_of(question, reverse)))
    return ("Galaxy Zoo galaxy. One random volunteer's answer:\n"
            f"Question {question}: {DESCRIBE.get(question, question)}\n" + listed
            + f"\n{NOT_ASKED} = nobody was asked\nLetter only.")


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
        found = {q: self.both(q, image) for q in api.QUESTIONS}
        return api.result(api.clip(api.normalise(api.values(found))))


CONFIG = {'image_size': 256, 'lora_rank': 16, 'lora_layers': 'attn', 'train_vision': False, 'lr': 0.0006,
          'batch_size': 2, 'grad_accum': 4, 'grad_checkpoint': False, 'augment': 'flip_rot90', 'warmup_steps': 20}


def fnv(text):
    h = 2166136261
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 16777619) % 4294967296
    return h


def target_reply(request_text, fractions):
    """Every request asks about one question (named in the line 'Question <name>:'). Its answers are listed as lines
    '<letter> = <answer>', in forward or reversed order, plus the line 'N = nobody was asked'. The reply is one letter.
    A question nobody was asked for this galaxy (its fractions are None) gets the letter N. Otherwise the letter is
    the one listed for the answer at position u in the galaxy's vote shares for that question (answers in
    api.QUESTIONS order, cumulative shares, each clipped to [0, 1] and divided by their sum). u in (0, 1) is a fixed
    FNV-1a hash of the question name and the galaxy's 30 fractions written to four decimals. For the reversed
    listing u is shifted by one half (wrapping round), so the two orders get antithetic draws. If the shares sum to
    0, they are taken as equal."""
    text = request_text or ""
    m = QUESTION_MARK.search(text)
    question = m.group(1) if m and m.group(1) in api.QUESTIONS else api.FIRST_QUESTION
    answers = api.QUESTIONS[question]
    values = fractions[api.question_slice(question)]
    if any(v is None for v in values):
        return NOT_ASKED
    k = len(answers)
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    shares = [v / total for v in values] if total > 0 else [1.0 / k] * k
    listing = {}
    for letter, answer in LISTED.findall(text):
        if answer in answers and answer not in listing:
            listing[answer] = letter
    listed = [a for a, _ in sorted(listing.items(), key=lambda kv: kv[1])]
    reverse = k > 1 and listed == list(answers)[::-1]
    key = question + "|" + ",".join("-" if v is None else f"{v:.4f}" for v in fractions)
    u = (fnv(key) + 0.5) / 4294967296
    if reverse:
        u = (u + 0.5) % 1.0
    cumulative = 0.0
    picked = k - 1
    for i, s in enumerate(shares):
        cumulative += s
        if u < cumulative:
            picked = i
            break
    return listing.get(answers[picked], LETTERS[picked])
