"""The 0.2196 tree-walked split-digit program, character for character apart from this docstring, IDEA and
CONFIG. Two-answer questions take one split digit. Questions with three or more answers take one digit per
answer. The readout is the expected value over the digit-token probabilities, and the walk asks a follow-up
only when a leading answer's value is missing or above 0.

Moving to fewer image tokens and more training pairs gave only small gains (0.2303 -> 0.2296 -> 0.2285), which
suggests that a LoRA on the language model alone over a frozen general-purpose encoder is the ceiling. Bars,
spiral arms and edge-on disks are faint and small.

This config trains the vision tower too, avoiding the two earlier failures:
* it collapsed to a constant at rank 32, lr 3e-4, batch 16, native size: this run uses lr 2e-4, rank 16 and a
  150-step warmup, so the encoder's LoRA starts slowly;
* it ran out of memory at batch 32 at 224 px: this run uses batch 16 at 224 px, half the activations of that
  run. Batch 16 at native size, with about three times the image tokens, already fitted.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "The 0.2196 tree-walked split-digit program with the vision tower trained gently (rank 16, lr 2e-4, batch 16, 150 warmup steps, 224px) to lift the frozen-feature ceiling."

CONFIG = {'image_size': 224, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': True, 'lr': 0.0002,
          'batch_size': 16, 'grad_accum': 1, 'grad_checkpoint': False, 'augment': 'flip_rot90',
          'warmup_steps': 150}

DIGITS = [str(d) for d in range(10)]

QUESTION_TEXT = {
    "smooth-or-featured": "Smooth and rounded, featured or a disk, or a star/artifact?",
    "disk-edge-on": "Is it a disk seen edge-on?",
    "has-spiral-arms": "Any sign of spiral arms?",
    "bar": "Is there a bar through the centre?",
    "bulge-size": "How prominent is the central bulge?",
    "something-odd": "Anything odd about it?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "edge-on-bulge": "Bulge shape of the edge-on disk?",
    "spiral-winding": "How tightly wound are the arms?",
    "spiral-arm-count": "How many spiral arms?",
}


def text_of(q):
    return QUESTION_TEXT.get(q, q.replace("-", " ") + "?")


def is_split(q):
    return len(api.QUESTIONS[q]) == 2


def split_marker(q):
    return f"split of question '{q}'"


def digit_marker(q, a):
    return f"answer '{a}' of question '{q}'"


def split_instructions(q):
    a0, a1 = api.QUESTIONS[q]
    return (f"SDSS galaxy image. Galaxy Zoo question: '{text_of(q)}' Answers: {a0}, {a1}. Give the "
            f"{split_marker(q)} as one digit 0-9: how many ninths of the volunteers chose '{a0}' (0 none, 9 all); "
            f"the rest chose '{a1}'.")


def digit_instructions(q, a):
    answers = ", ".join(api.QUESTIONS[q])
    return (f"SDSS galaxy image. Galaxy Zoo question: '{text_of(q)}' Answers: {answers}. What share of volunteers "
            f"chose the {digit_marker(q, a)}? Reply with one digit 0-9 (0 none, 9 all, steps of one ninth).")


def key(q, a):
    return q + "|" + a


def roots():
    children = {f for fs in api.FOLLOW_UP.values() for f in fs}
    rest = [q for q in api.QUESTIONS if q not in children and q != api.FIRST_QUESTION]
    return [api.FIRST_QUESTION] + rest


def tasks_of(q):
    if is_split(q):
        return [(q, None)]
    return [(q, a) for a in api.QUESTIONS[q]]


def question_values(q, got):
    if is_split(q):
        v = got.get((q, None))
        return list(v) if v is not None else [api.NO_VALUE] * 2
    return [got.get((q, a)) for a in api.QUESTIONS[q]]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.split = {q: dspy.Predict(api.GalaxyVotes.with_instructions(split_instructions(q)))
                      for q in api.QUESTIONS if is_split(q)}
        self.rate = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(digit_instructions(q, a)))
                     for q, a in api.ANSWERS if not is_split(q)}

    def forward(self, image):
        lm = api.lm()

        def run(task):
            q, a = task
            pred = self.split[q] if a is None else self.rate[key(q, a)]
            with dspy.context(lm=lm):
                try:
                    probs = api.ask_probabilities(pred, image, DIGITS, max_tokens=2)
                except Exception:
                    return task, None
            ps = [float(probs.get(o) or 0.0) for o in DIGITS]
            total = sum(ps)
            if total <= 0:
                return task, None
            first = sum(d * p for d, p in enumerate(ps)) / (9 * total)
            if a is None:
                second = sum((9 - d) * p for d, p in enumerate(ps)) / (9 * total)
                return task, [first, second]
            return task, first

        found, asked = {}, set()
        frontier = roots()
        with ThreadPoolExecutor(max_workers=16) as ex:
            while frontier:
                asked.update(frontier)
                tasks = [t for q in frontier for t in tasks_of(q)]
                got = dict(ex.map(run, tasks))
                nxt = []
                for q in frontier:
                    vals = question_values(q, got)
                    found[q] = vals
                    for a, v in zip(api.QUESTIONS[q], vals):
                        if v is None or v > 0:
                            for f in api.FOLLOW_UP.get((q, a), ()):
                                if f not in asked and f not in nxt:
                                    nxt.append(f)
                frontier = nxt
        return api.result(api.clip(api.normalise(api.values(found))))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """The single digit this program's request asks for.

    A split request (it contains "split of question '<question>'", for the two-answer questions) gets
    round(9 * share of the question's first answer). The share is the vote fraction, clipped and divided by the
    question's sum. A question nobody was asked for this galaxy (its fractions are None) gets equal shares: the
    digit round(9 * 0.5) = "4".

    A digit request (it contains "answer '<answer>' of question '<question>'", for questions with three or more
    answers) gets round(9 * share) of that answer. A question nobody was asked gets equal shares: round(9 / k),
    with k the question's number of answers.

    A request that names neither (none here) gets the digit of equal shares of the first question, round(9 / k)."""
    for q in api.QUESTIONS:
        if is_split(q) and split_marker(q) in request_text:
            return str(int(round(9 * shares(q, fractions)[0])))
    for q, a in api.ANSWERS:
        if not is_split(q) and digit_marker(q, a) in request_text:
            return str(int(round(9 * shares(q, fractions)[api.QUESTIONS[q].index(a)])))
    return str(int(round(9 / len(api.QUESTIONS[api.FIRST_QUESTION]))))
