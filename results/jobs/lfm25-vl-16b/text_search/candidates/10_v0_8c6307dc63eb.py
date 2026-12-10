"""One request per question, all ten questions asked for every galaxy, so no scored question is left unread. Each
request is the image, then an instruction about that one question, tagged "[question <name>]". The reply is a
single digit. Only the probabilities of the first written token are read (api.ask_probabilities, at most 2 new
tokens).

* A question with two answers (a, b) asks: "of nine volunteers who were asked, how many answered a?". Each digit d
  from 0 to 9 stands for the split a = d/9, b = (9-d)/9. The program returns the expected value of that split over
  the digits' probabilities, the probabilities taken relative to their sum over the ten digit tokens.
* A question with k > 2 answers asks for the digit (1..k) of the answer most volunteers chose. The expected value of
  the chosen answer's one-hot over the k digits' probabilities is each digit's probability. Those values are then
  divided by their sum.

Values are clipped. A question whose answer tokens all get probability 0 (or whose call fails) stays without a
value.

Why: this program scored best so far (0.2410) at 224 px with rank 16. This candidate changes only the training and
serving config. Images stay at full size (424 px), so bars, thin arms and small bulges are not lost to downscaling.
The language LoRA is rank 32 with lr 4e-4. The requests are short (one-token replies), so batch 8 at full size fits;
an earlier full-size compact-text candidate with longer sequences trained at batch 8 without trouble. The ten
prefills per galaxy are cheap enough to score well inside the limit.

No optimisation step. No examples. The program carries no numbers of its own. The 9 is the scale named in the
question text, not a fitted value."""

import re

import dspy

from search import program_api as api

IDEA = "Best-so-far per-question token-probability program (nine-count split / majority digit) at full image size with language LoRA rank 32."

CONFIG = {'lora_rank': 32, 'lr': 0.0004, 'batch_size': 8, 'grad_accum': 2, 'warmup_steps': 30, 'augment': 'flip_rot90'}

INTRO = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered questions "
         "about its shape. ")

DIGITS = tuple(str(d) for d in range(10))
TAG = re.compile(r"\[question ([a-z0-9-]+)\]")


def is_split(question):
    return len(api.QUESTIONS[question]) == 2


def options(question):
    if is_split(question):
        return DIGITS
    return tuple(str(i + 1) for i in range(len(api.QUESTIONS[question])))


def instructions(question):
    answers = api.QUESTIONS[question]
    if is_split(question):
        a, b = answers
        return (INTRO + f"[question {question}] This request is about the question '{question}', whose answers are "
                f"'{a}' and '{b}'. Think of nine of the volunteers who were asked this question. How many of the "
                f"nine answered '{a}' (the others answered '{b}')? Reply with a single digit from 0 to 9 and nothing "
                "else.")
    listed = ", ".join(f"{i + 1} = {a}" for i, a in enumerate(answers))
    return (INTRO + f"[question {question}] This request is about the question '{question}', whose answers are: "
            f"{listed}. Which answer did the largest share of the volunteers who were asked this question choose? "
            "Reply with the single digit of that answer and nothing else.")


def probs_of(res, opts):
    """The probabilities the reply's first token gives the option tokens (0 where an option is not listed); None
    when they are all 0."""
    if isinstance(res, dict) and isinstance(res.get("probabilities"), dict):
        res = res["probabilities"]
    if not isinstance(res, dict):
        return None
    ps = []
    for o in opts:
        p = res.get(o)
        try:
            p = float(p) if p is not None else 0.0
        except (TypeError, ValueError):
            p = 0.0
        ps.append(max(0.0, p))
    return ps if sum(ps) > 0 else None


def read(question, res):
    k = len(api.QUESTIONS[question])
    ps = probs_of(res, options(question))
    if ps is None:
        return [None] * k
    total = sum(ps)
    if is_split(question):
        first = sum(p * d / 9.0 for d, p in enumerate(ps)) / total
        second = sum(p * (9 - d) / 9.0 for d, p in enumerate(ps)) / total
        return [first, second]
    return [p / total for p in ps]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q in api.QUESTIONS:
            try:
                res = api.ask_probabilities(self.ask[q], image, list(options(q)), max_tokens=2)
            except Exception:
                res = None
            found[q] = read(q, res)
        return api.result(api.clip(api.values(found)))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    vals = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in vals):
        return [1.0 / k] * k
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    return [v / total for v in vals] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """Every request of this program is about one question, named by its tag "[question <name>]" in the request
    text. The target is the one answer token the model should write.
    * Two-answer question: the digit round(9 * s) (halves rounded up, kept within 0..9), s being the volunteers'
      share of the question's first answer.
    * Question with k > 2 answers: the digit (1..k) of the answer with the largest share; on a tie, the earliest
      answer.
    A question nobody was asked for this galaxy (its fractions are None) counts as equal shares. That gives "5" for
    a two-answer question and "1" for a question with more answers. A request without a known tag (this does not
    happen in this program) gets "0"."""
    m = TAG.search(str(request_text))
    if not m or m.group(1) not in api.QUESTIONS:
        return "0"
    q = m.group(1)
    vals = shares(q, fractions)
    if is_split(q):
        return str(min(9, max(0, int(9.0 * vals[0] + 0.5))))
    best = max(range(len(vals)), key=lambda i: (vals[i], -i))
    return str(best + 1)
