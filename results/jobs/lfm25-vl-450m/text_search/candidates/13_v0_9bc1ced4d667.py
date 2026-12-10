"""One-token digit calls with the expected value over digit-token probabilities, walking the question tree
level by level. This is the 0.2196 program with one change to the first question. Every config field is the
same.

The 0.2196 program improved on the 30-digit one mainly by asking each two-answer question as ONE split digit.
One distribution then gives both answers, so they cannot contradict each other and no normalisation has to
reconcile two independent estimates. smooth-or-featured is asked of every galaxy and holds 3 of the scored
cells of each one. It was still asked as three independent digits.

Here smooth-or-featured takes two calls:
* a split digit d: of the volunteers who chose 'smooth' or 'featured-or-disk', d/9 chose 'smooth' and
  (9 - d)/9 chose 'featured-or-disk'. Each value is the expected value of its share over the digit-token
  probabilities;
* a digit for 'artifact' (its share in ninths), as before.
The question's three values are then divided by their sum, the normalisation every earlier program used. The
artifact share is almost always a few percent, so smooth and featured come out nearly exactly. No other
arithmetic is done.

The other questions are as in the 0.2196 program: two-answer questions as one split digit, and questions with
three or more answers as one digit per answer. A follow-up is asked only when the value of an answer that leads
to it is missing or above 0. Values are divided per question by their sum and clipped. A question the walk never
reached stays without a value.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Tree-walked split-digit program (0.2196) with smooth-or-featured asked as a coherent smooth-vs-featured split digit plus an artifact digit (normalised), instead of three independent digits."

CONFIG = {'image_size': 224, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0005,
          'batch_size': 32, 'augment': 'flip_rot90', 'warmup_steps': 40}

DIGITS = [str(d) for d in range(10)]

PAIR = {"smooth-or-featured": ("smooth", "featured-or-disk")}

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


def has_pair(q):
    return q in PAIR and not is_split(q) and all(a in api.QUESTIONS[q] for a in PAIR[q])


def split_marker(q):
    return f"split of question '{q}'"


def digit_marker(q, a):
    return f"answer '{a}' of question '{q}'"


def split_instructions(q):
    if has_pair(q):
        a0, a1 = PAIR[q]
        answers = ", ".join(api.QUESTIONS[q])
        return (f"SDSS galaxy image. Galaxy Zoo question: '{text_of(q)}' Answers: {answers}. Among the volunteers "
                f"who chose '{a0}' or '{a1}', give the {split_marker(q)} as one digit 0-9: how many ninths of them "
                f"chose '{a0}' (0 none, 9 all); the rest chose '{a1}'.")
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


def is_digit_answer(q, a):
    if is_split(q):
        return False
    if has_pair(q) and a in PAIR[q]:
        return False
    return True


def roots():
    children = {f for fs in api.FOLLOW_UP.values() for f in fs}
    rest = [q for q in api.QUESTIONS if q not in children and q != api.FIRST_QUESTION]
    return [api.FIRST_QUESTION] + rest


def tasks_of(q):
    tasks = []
    if is_split(q) or has_pair(q):
        tasks.append((q, None))
    tasks += [(q, a) for a in api.QUESTIONS[q] if is_digit_answer(q, a)]
    return tasks


def question_values(q, got):
    if is_split(q):
        v = got.get((q, None))
        return list(v) if v is not None else [api.NO_VALUE] * 2
    if has_pair(q):
        v = got.get((q, None))
        pair = dict(zip(PAIR[q], v)) if v is not None else {}
        return [pair.get(a, api.NO_VALUE) if a in PAIR[q] else got.get((q, a)) for a in api.QUESTIONS[q]]
    return [got.get((q, a)) for a in api.QUESTIONS[q]]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.split = {q: dspy.Predict(api.GalaxyVotes.with_instructions(split_instructions(q)))
                      for q in api.QUESTIONS if is_split(q) or has_pair(q)}
        self.rate = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(digit_instructions(q, a)))
                     for q, a in api.ANSWERS if is_digit_answer(q, a)}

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

    A split request contains "split of question '<question>'".
    * For smooth-or-featured, it gets round(9 * s), where s is the share of 'smooth' among the volunteers who
      chose 'smooth' or 'featured-or-disk': smooth / (smooth + featured-or-disk), with the fractions clipped and
      divided by the question's sum. When neither answer has votes, s = 0.5, giving "4".
    * For a two-answer question, it gets round(9 * share of the first answer), with the share clipped and
      divided by the question's sum.
    A question nobody was asked for this galaxy (its fractions are None) gets equal shares, so the digit is
    round(9 * 0.5) = "4".

    A digit request contains "answer '<answer>' of question '<question>'". It is used for 'artifact' and for
    every answer of the other questions with three or more answers. It gets round(9 * share) of that answer. A
    question nobody was asked gets equal shares: round(9 / k), with k the question's number of answers.

    A request that names neither (none here) gets round(9 / k) of the first question."""
    for q in api.QUESTIONS:
        if (is_split(q) or has_pair(q)) and split_marker(q) in request_text:
            sh = shares(q, fractions)
            if has_pair(q):
                i0 = api.QUESTIONS[q].index(PAIR[q][0])
                i1 = api.QUESTIONS[q].index(PAIR[q][1])
                tot = sh[i0] + sh[i1]
                share = sh[i0] / tot if tot > 0 else 0.5
            else:
                share = sh[0]
            return str(int(round(9 * share)))
    for q, a in api.ANSWERS:
        if is_digit_answer(q, a) and digit_marker(q, a) in request_text:
            return str(int(round(9 * shares(q, fractions)[api.QUESTIONS[q].index(a)])))
    return str(int(round(9 / len(api.QUESTIONS[api.FIRST_QUESTION]))))
