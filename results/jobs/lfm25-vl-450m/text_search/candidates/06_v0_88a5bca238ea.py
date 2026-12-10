"""Two- and three-answer questions are asked in one request each. The reply is a single code letter that stands
for a whole split of the votes, taken from a fixed grid. Two answers use steps of 10% (A = yes 100 / no 0, ...,
K = yes 0 / no 100). Three answers use steps of 25% (15 codes). The grid is generated, not fitted, and the legend
is written in the request. The adapter is trained with the code of the galaxy's split, rounded to the grid by
largest remainder, as the target.

At scoring time the program reads the probabilities of the code letters. Each answer's value is the expected
value of that answer's share over the code-token probabilities: each code token is a full split, so this is the
expected value over answer tokens. The four- and six-answer questions (bulge-size, spiral-arm-count) are asked
per answer as a digit 0-9, as in the 0.2303 program. Their expected digit is divided by 9.

That is 18 one-token calls per galaxy instead of 30. Training sees about 1.7 times as many distinct galaxies in
the same 20 minutes, and a question's answers come from one distribution, so they cannot contradict each other.
Values are divided per question by their sum and clipped.
"""

import itertools
import math
import string
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "One code-letter call per 2/3-answer question (a token = a whole vote split on a 10%/25% grid, expected value over code probabilities), digit calls for the rest: 18 one-token calls."

CONFIG = {'lora_rank': 16, 'lr': 0.0004, 'batch_size': 16, 'augment': 'flip_rot90'}

STEPS = {2: 10, 3: 4}
DIGITS = [str(d) for d in range(10)]

QUESTION_TEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk, or does it show features or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd about the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def is_code_question(q):
    return len(api.QUESTIONS[q]) in STEPS


def codebook(q):
    """(n, points): every split of n units over the question's answers, first (n, 0, ...)."""
    k = len(api.QUESTIONS[q])
    n = STEPS[k]
    pts = [p for p in itertools.product(range(n, -1, -1), repeat=k) if sum(p) == n]
    return n, pts


def letters(q):
    return list(string.ascii_uppercase[:len(codebook(q)[1])])


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def units(sh, n):
    """Shares rounded to whole units summing to n (largest remainder, ties to the earlier answer)."""
    raw = [s * n for s in sh]
    base = [int(math.floor(r + 1e-9)) for r in raw]
    rest = n - sum(base)
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[:max(rest, 0)]:
        base[i] += 1
    return tuple(base)


def code_marker(q):
    return f"code of question '{q}'"


def digit_marker(question, answer):
    return f"answer '{answer}' of question '{question}'"


def code_instructions(q):
    answers = api.QUESTIONS[q]
    text = QUESTION_TEXT.get(q, q.replace("-", " ") + "?")
    n, pts = codebook(q)
    legend = "\n".join(f"{L} = " + ", ".join(f"{a} {int(round(100 * c / n))}%" for a, c in zip(answers, p))
                       for L, p in zip(letters(q), pts))
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{text}' The answers were: {', '.join(answers)}. Estimate how the volunteers' votes were split and "
            f"reply with the {code_marker(q)}: a single letter, the one whose split below is closest.\n" + legend)


def digit_instructions(question, answer):
    answers = ", ".join(api.QUESTIONS[question])
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{text}' The answers were: {answers}. Estimate what share of the volunteers chose the "
            f"{digit_marker(question, answer)}. Reply with a single digit from 0 to 9: 0 means none of them, 9 "
            "means all of them, each step is one ninth of the volunteers.")


def key(question, answer):
    return question + "|" + answer


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.code = {q: dspy.Predict(api.GalaxyVotes.with_instructions(code_instructions(q)))
                     for q in api.QUESTIONS if is_code_question(q)}
        self.rate = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(digit_instructions(q, a)))
                     for q, a in api.ANSWERS if not is_code_question(q)}

    def forward(self, image):
        lm = api.lm()
        tasks = []
        for q in api.QUESTIONS:
            if is_code_question(q):
                tasks.append(("code", q, None))
            else:
                tasks += [("digit", q, a) for a in api.QUESTIONS[q]]

        def run(task):
            kind, q, a = task
            with dspy.context(lm=lm):
                try:
                    if kind == "code":
                        opts = letters(q)
                        probs = api.ask_probabilities(self.code[q], image, opts, max_tokens=2)
                    else:
                        opts = DIGITS
                        probs = api.ask_probabilities(self.rate[key(q, a)], image, opts, max_tokens=2)
                except Exception:
                    return task, None
            ps = [float(probs.get(o) or 0.0) for o in opts]
            total = sum(ps)
            if total <= 0:
                return task, None
            if kind == "code":
                n, pts = codebook(q)
                k = len(api.QUESTIONS[q])
                return task, [sum(p * pt[i] for p, pt in zip(ps, pts)) / (n * total) for i in range(k)]
            return task, sum(int(o) * p for o, p in zip(opts, ps)) / (9 * total)

        with ThreadPoolExecutor(max_workers=16) as ex:
            got = dict(ex.map(run, tasks))

        per_q = {}
        for q in api.QUESTIONS:
            k = len(api.QUESTIONS[q])
            if is_code_question(q):
                vals = got.get(("code", q, None))
                per_q[q] = vals if vals is not None else [api.NO_VALUE] * k
            else:
                per_q[q] = [got.get(("digit", q, a)) for a in api.QUESTIONS[q]]
        return api.result(api.clip(api.normalise(api.values(per_q))))


def target_reply(request_text, fractions):
    """The single token this program's request asks for.

    A code request (it contains "code of question '<question>'", for the two- and three-answer questions) gets the
    code letter of the galaxy's split. The split is the question's vote fractions (clipped, divided by their sum),
    rounded to the grid by largest remainder: tenths for two answers, quarters for three. A question nobody was
    asked for this galaxy (its fractions are None) gets equal shares rounded the same way: 5/5 tenths for two
    answers, and 2/1/1 quarters for three (the first answer takes the leftover quarter).

    A digit request (it contains "answer '<answer>' of question '<question>'", for bulge-size and
    spiral-arm-count) gets the digit round(9 * share) of that answer's share. A question nobody was asked gets
    equal shares: round(9 / k).

    A request that names neither (none here) gets the code of equal shares of the first question."""
    for q in api.QUESTIONS:
        if is_code_question(q) and code_marker(q) in request_text:
            n, pts = codebook(q)
            return letters(q)[pts.index(units(shares(q, fractions), n))]
    for q, a in api.ANSWERS:
        if not is_code_question(q) and digit_marker(q, a) in request_text:
            share = shares(q, fractions)[api.QUESTIONS[q].index(a)]
            return str(int(round(9 * share)))
    q = api.FIRST_QUESTION
    k = len(api.QUESTIONS[q])
    if is_code_question(q):
        n, pts = codebook(q)
        return letters(q)[pts.index(units([1.0 / k] * k, n))]
    return str(int(round(9 / k)))
