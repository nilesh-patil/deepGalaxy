"""The 0.2196 tree-walked split-digit program (one split digit per two-answer question, one digit per answer
otherwise, expected value over digit-token probabilities, follow-ups only where a leading answer's value is
missing or above 0), made as cheap per request as possible.

Why 160 px gave almost nothing over 224 px: the LFM2-VL image processor raises every image to at least
min_image_tokens (64 by default). 160 px and 224 px images therefore both cost about 64 tokens, and the small
gain of the 160 px run came from its shorter text. Native size (about 175 tokens) to 64 tokens cost no
accuracy. So this config lowers the floor itself:
* image_size 192 with processor_kwargs min_image_tokens 16 / max_image_tokens 36 and no tiling: 12 x 12
  patches of 16 px, downsampled 2x2, is 36 image tokens;
* the shortest request text that still names the question or answer (the fine-tuned model needs no prose);
* batch 64 and lr 6e-4, the direction that helped (b16/4e-4 -> b32/5e-4 -> b48/6e-4).
A request should be about half the length of the 0.2196 program's, which gives about twice the training steps'
worth of pairs and shorter scoring.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Tree-walked split-digit program with ~36 image tokens (processor min/max_image_tokens lowered, 192px, no tiling), minimal request text, batch 64, lr 6e-4: about 2x the training pairs per 20 min."

CONFIG = {'image_size': 192,
          'processor_kwargs': {'min_image_tokens': 16, 'max_image_tokens': 36, 'do_image_splitting': False},
          'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0006, 'batch_size': 64,
          'augment': 'flip_rot90', 'warmup_steps': 60}

DIGITS = [str(d) for d in range(10)]


def is_split(q):
    return len(api.QUESTIONS[q]) == 2


def split_marker(q):
    return f"split of question '{q}'"


def digit_marker(q, a):
    return f"answer '{a}' of question '{q}'"


def split_instructions(q):
    a0, a1 = api.QUESTIONS[q]
    return (f"Galaxy Zoo ({a0}, {a1}). The {split_marker(q)}: ninths of volunteers choosing '{a0}', the rest "
            f"'{a1}'. One digit 0-9.")


def digit_instructions(q, a):
    answers = ", ".join(api.QUESTIONS[q])
    return f"Galaxy Zoo ({answers}). Volunteers choosing the {digit_marker(q, a)}, in ninths: one digit 0-9."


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
