"""The tree-walked split-digit program, as cheap per pair as the processor allows.

Going from 64 to 36 image tokens cost nothing and helped (0.2196 -> 0.2134), so the image is not yet the
bottleneck. This file drops to 16 image tokens: a 128 px image with no tiling, 8 x 8 patches of 16 px,
downsampled 2 x 2. 128 px of the full 424 px frame keeps the central galaxy at about the scale of the classic
Galaxy Zoo CNN input (a 207 px central crop downsampled to 69 px).

The request text is a bare tag, "[question/answer] 0-9". With the image tokens and the text together, a pair is
about 40 tokens instead of about 85, so each step of batch 64 (the largest batch allowed) is roughly half as
costly as before and the 1200 s of training clock covers about twice the pairs.

The program:
* Each request asks for one digit d: the ninths of the volunteers who chose the named answer.
* A two-answer question is asked once, about its first answer. Its digit is a whole split: d/9 and (9 - d)/9.
* A question with three or more answers is asked once per answer.
* The readout is the expected value over the digit-token probabilities.
* The walk asks a follow-up only when the value of an answer leading to it is missing or above 0.

Values are divided per question by their sum and clipped. A question that was never reached stays without a
value.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Tree-walked split-digit program at the processor's floor: 128px / 16 image tokens, bare tag requests, batch 64 on half-length pairs (~2x the pairs of the 0.2134 run)."

CONFIG = {'image_size': 128,
          'processor_kwargs': {'min_image_tokens': 16, 'max_image_tokens': 16, 'do_image_splitting': False},
          'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0006, 'batch_size': 64,
          'augment': 'flip_rot90', 'warmup_steps': 60}

DIGITS = [str(d) for d in range(10)]


def is_split(q):
    return len(api.QUESTIONS[q]) == 2


def marker(q, a):
    return f"[{q}/{a}]"


def instructions(q, a):
    return f"{marker(q, a)} 0-9"


def key(q, a):
    return q + "|" + a


def tasks_of(q):
    if is_split(q):
        return [(q, api.QUESTIONS[q][0])]
    return [(q, a) for a in api.QUESTIONS[q]]


def roots():
    children = {f for fs in api.FOLLOW_UP.values() for f in fs}
    rest = [q for q in api.QUESTIONS if q not in children and q != api.FIRST_QUESTION]
    return [api.FIRST_QUESTION] + rest


def question_values(q, got):
    if is_split(q):
        v = got.get((q, api.QUESTIONS[q][0]))
        return list(v) if v is not None else [api.NO_VALUE] * 2
    return [got.get((q, a)) for a in api.QUESTIONS[q]]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.rate = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a)))
                     for q in api.QUESTIONS for (q2, a) in tasks_of(q)}

    def forward(self, image):
        lm = api.lm()

        def run(task):
            q, a = task
            with dspy.context(lm=lm):
                try:
                    probs = api.ask_probabilities(self.rate[key(q, a)], image, DIGITS, max_tokens=2)
                except Exception:
                    return task, None
            ps = [float(probs.get(o) or 0.0) for o in DIGITS]
            total = sum(ps)
            if total <= 0:
                return task, None
            first = sum(d * p for d, p in enumerate(ps)) / (9 * total)
            if is_split(q):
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

    Every request contains the tag "[<question>/<answer>]". It gets round(9 * share), where share is that
    answer's vote fraction among the question's answers (clipped to [0, 1] and divided by the question's sum).
    For a two-answer question the tag names the first answer, so the digit is that question's split.

    A question nobody was asked for this galaxy (its fractions are None) gets equal shares: the digit
    round(9 / k), with k the question's number of answers ("4" for two answers, "3" for three, "2" for four and
    "2" for six).

    A request that names no tag (none here) gets round(9 / k) of the first question."""
    for q, a in api.ANSWERS:
        if marker(q, a) in request_text:
            return str(int(round(9 * shares(q, fractions)[api.QUESTIONS[q].index(a)])))
    return str(int(round(9 / len(api.QUESTIONS[api.FIRST_QUESTION]))))
