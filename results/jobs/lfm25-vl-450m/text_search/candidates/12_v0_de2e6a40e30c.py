"""One request per question: 10 one-token requests per galaxy, all in parallel. That is a third of the pairs per
galaxy of the 30-digit program, so training sees about three times as many distinct galaxies in 20 minutes. Each
pair is a classification target that a small model learns quickly.

* A two-answer question asks for its split as one digit d: d/9 of the volunteers chose the first answer and
  (9 - d)/9 the second. Each answer's value is the expected value of its share over the digit-token
  probabilities. Each digit stands for a whole split, as in the accepted code-letter program.
* A question with three or more answers lists them as letters (A, B, C, ...) and asks which answer most
  volunteers chose. The adapter is trained with the letter of the largest vote fraction. Each letter stands for
  the split where that answer has all the votes, so the expected value of an answer's share over the
  letter-token probabilities is that letter's probability. A model trained with cross-entropy on noisy
  plurality labels spreads its probability over the answers an image leaves open, which tracks how volunteers
  split.

Values are divided per question by their sum and clipped. There are no legends, so the requests stay short
(the code-letter program's long legends slowed its training).
"""

import string
from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "Ten one-token calls per galaxy: 2-answer questions as a split digit (expected value), multi-answer questions as the plurality answer's letter read as probabilities; 3x the galaxies of the 30-digit program."

CONFIG = {'image_size': 224, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0004,
          'batch_size': 32, 'augment': 'flip_rot90', 'warmup_steps': 40}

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


def letters(q):
    return list(string.ascii_uppercase[:len(api.QUESTIONS[q])])


def split_marker(q):
    return f"split of question '{q}'"


def pick_marker(q):
    return f"answer most volunteers chose for question '{q}'"


def split_instructions(q):
    a0, a1 = api.QUESTIONS[q]
    return (f"SDSS galaxy image. Galaxy Zoo question: '{text_of(q)}' Answers: {a0}, {a1}. Give the "
            f"{split_marker(q)} as one digit 0-9: how many ninths of the volunteers chose '{a0}' (0 none, 9 all); "
            f"the rest chose '{a1}'.")


def pick_instructions(q):
    listed = ", ".join(f"{L} {a}" for L, a in zip(letters(q), api.QUESTIONS[q]))
    return (f"SDSS galaxy image. Galaxy Zoo question: '{text_of(q)}' Answers: {listed}. Which is the "
            f"{pick_marker(q)}? Reply with one letter.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(
            split_instructions(q) if is_split(q) else pick_instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        lm = api.lm()

        def run(q):
            k = len(api.QUESTIONS[q])
            opts = DIGITS if is_split(q) else letters(q)
            with dspy.context(lm=lm):
                try:
                    probs = api.ask_probabilities(self.ask[q], image, opts, max_tokens=2)
                except Exception:
                    return q, [api.NO_VALUE] * k
            ps = [float(probs.get(o) or 0.0) for o in opts]
            total = sum(ps)
            if total <= 0:
                return q, [api.NO_VALUE] * k
            if is_split(q):
                first = sum(d * p for d, p in enumerate(ps)) / (9 * total)
                second = sum((9 - d) * p for d, p in enumerate(ps)) / (9 * total)
                return q, [first, second]
            return q, [p / total for p in ps]

        with ThreadPoolExecutor(max_workers=len(api.QUESTIONS)) as ex:
            found = dict(ex.map(run, list(api.QUESTIONS)))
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
    """The single token this program's request asks for.

    A split request (it contains "split of question '<question>'", for the two-answer questions) gets the digit
    round(9 * share of the first answer). The share is the vote fraction, clipped and divided by the question's
    sum. A question nobody was asked for this galaxy (its fractions are None) gets equal shares: the digit
    round(9 * 0.5) = "4".

    A pick request (it contains "answer most volunteers chose for question '<question>'", for questions with three
    or more answers) gets the letter (A for the first answer of api.QUESTIONS[question], B for the second, ...) of
    the answer with the largest share; a tie goes to the earlier answer. A question nobody was asked gets equal
    shares, so the tie gives "A".

    A request that names neither (none here) gets "A"."""
    for q in api.QUESTIONS:
        if is_split(q) and split_marker(q) in request_text:
            return str(int(round(9 * shares(q, fractions)[0])))
        if not is_split(q) and pick_marker(q) in request_text:
            sh = shares(q, fractions)
            best = max(range(len(sh)), key=lambda j: (sh[j], -j))
            return letters(q)[best]
    return "A"
