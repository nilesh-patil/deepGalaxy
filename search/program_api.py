"""What a candidate of the search over programs is handed (rules: ``results/protocol_dspy_autoresearch.md``).

A candidate file may import ``dspy``, this module (``from search import program_api as api``) and a short list
of standard-library modules (``search/program_check.py``); nothing else. Everything it learns about the data
comes from here.

A candidate file holds

* ``IDEA = "<one line>"``;
* ``class Program(dspy.Module)`` whose ``__init__`` takes no argument besides ``self`` and whose
  ``forward(self, image)`` takes one galaxy image (a ``dspy.Image``) and returns ``api.result(values)``
  (a ``dspy.Prediction`` whose field ``fractions`` holds them): the 30 values in the order of ``api.ANSWERS``, each a number or ``api.NO_VALUE`` (``None``) where the
  model's reply gave none. A place without a value is never filled by the program: the scorer puts 1/k there;
* optionally ``def optimise(program)``: the optimisation step. It may run a DSPy optimiser (``dspy.GEPA``,
  ``dspy.MIPROv2``, ``dspy.BootstrapFewShot`` ...) on ``api.pool()`` with ``api.metric``, using
  ``api.proposer_lm()`` as the reflection or prompt model, and hands its current best program to the harness
  with ``api.handover(program)`` whenever it likes; what it returns is handed over too. It has
  ``api.time_left()`` seconds; at zero it is stopped and the last program handed over is the candidate.

The model is reached through ``api.lm()`` (the harness's own endpoint, greedy unless a call asks for samples,
at most 512 new tokens per call). The helpers ``api.ask``, ``api.ask_probabilities`` and ``api.ask_samples``
send one predictor's request as one user turn: the image(s), then the instruction text (and any further
input fields as ``name: value`` lines); examples a predictor holds go before it as user and assistant turns.
A predictor called directly gets the same request inside ``with dspy.context(adapter=api.ImageAdapter())``.

What is learned is instruction text and the choice of examples, nothing else: arithmetic on the replies is
limited to turning percentages into fractions, the expected value over answer-token probabilities, plain
means of repeated replies, dividing a question's values by their sum, clipping to [0, 1], and combining a
parent question with its follow-ups only where needed to state what was asked. The helpers below do exactly
these and leave a place without a value empty.

The names of ``__all__`` are the whole interface; the source check refuses any other ``api.<name>``.
"""

from __future__ import annotations

import math
import re
import time

import dspy
from dspy.adapters.base import Prompt
from dspy.lm15 import Message, TextPart

from vlm.data import QUESTIONS as _QUESTIONS
from vlm.prompts import SEED_PROMPT as _SEED_PROMPT
from vlm.prompts import parse_answer as _parse_answer

__all__ = ["QUESTIONS", "ANSWERS", "N_VALUES", "FIRST_QUESTION", "FOLLOW_UP", "NO_VALUE", "MAX_NEW_TOKENS",
           "MAX_TOP_LOGPROBS", "SEED_INSTRUCTIONS", "FORMAT_LINES", "question_slice", "lm", "pool", "stored_prompt",
           "proposer_lm", "time_left", "handover", "ImageAdapter", "GalaxyVotes", "ask", "ask_samples",
           "ask_probabilities", "parse", "parse_question", "values", "mean", "normalise", "clip", "result",
           "values_of", "galaxy_rmse", "metric"]

# --- the question tree -------------------------------------------------------------------------------
QUESTIONS: dict[str, tuple[str, ...]] = {q: tuple(a) for q, a in _QUESTIONS.items()}
ANSWERS: tuple[tuple[str, str], ...] = tuple((q, a) for q, answers in QUESTIONS.items() for a in answers)
N_VALUES = len(ANSWERS)
FIRST_QUESTION = "smooth-or-featured"
# which questions each answer leads to (Galaxy Zoo 2 decision tree; the odd-feature question that follows
# "something-odd: yes" is not among the ten scored questions)
FOLLOW_UP: dict[tuple[str, str], tuple[str, ...]] = {
    ("smooth-or-featured", "smooth"): ("how-rounded",),
    ("smooth-or-featured", "featured-or-disk"): ("disk-edge-on",),
    ("smooth-or-featured", "artifact"): (),
    ("disk-edge-on", "yes"): ("bulge-shape",),
    ("disk-edge-on", "no"): ("bar",),
    ("bar", "yes"): ("has-spiral-arms",),
    ("bar", "no"): ("has-spiral-arms",),
    ("has-spiral-arms", "yes"): ("spiral-winding",),
    ("has-spiral-arms", "no"): ("bulge-size",),
    **{("spiral-winding", a): ("spiral-arm-count",) for a in QUESTIONS["spiral-winding"]},
    **{("spiral-arm-count", a): ("bulge-size",) for a in QUESTIONS["spiral-arm-count"]},
    **{("bulge-size", a): ("something-odd",) for a in QUESTIONS["bulge-size"]},
    **{("how-rounded", a): ("something-odd",) for a in QUESTIONS["how-rounded"]},
    **{("bulge-shape", a): ("something-odd",) for a in QUESTIONS["bulge-shape"]},
    ("something-odd", "yes"): (),
    ("something-odd", "no"): (),
}
NO_VALUE = None
MAX_NEW_TOKENS = 512
MAX_TOP_LOGPROBS = 20
SEED_INSTRUCTIONS = _SEED_PROMPT   # the plain prompt of the earlier stages
FORMAT_LINES = {q: f"{q}: " + " ".join(f"{a}=N" for a in answers) for q, answers in QUESTIONS.items()}

assert N_VALUES == 30 and set(FOLLOW_UP) == set(ANSWERS)


def question_slice(question: str) -> slice:
    """Where a question's answers sit among the 30 values."""
    start = 0
    for q, answers in QUESTIONS.items():
        if q == question:
            return slice(start, start + len(answers))
        start += len(answers)
    raise KeyError(question)


# --- what the harness installs --------------------------------------------------------------------------
class _Context:
    def __init__(self, lm, pool, instructions=None, handover=None, deadline=None, proposer=None):
        self.lm, self.pool, self.instructions = lm, tuple(pool), instructions
        self.handover, self.deadline, self.proposer = handover, deadline, proposer


_ctx: _Context | None = None


def _install(ctx: _Context | None) -> None:
    global _ctx
    _ctx = ctx


def _need() -> _Context:
    if _ctx is None:
        raise RuntimeError("the harness has not set up the program interface")
    return _ctx


def lm():
    """The model under test behind the harness's endpoint (a ``dspy`` language model). The harness has already
    made it the default (``dspy.configure(lm=...)``)."""
    return _need().lm


def pool() -> list:
    """The program pool: 2,000 galaxies of the training split (fewer in the short trial), each a
    ``dspy.Example`` with ``image`` (``dspy.Image``, the only input), ``galaxy_id``, ``fractions`` (30 vote
    fractions in the order of ``ANSWERS``, ``None`` for a question nobody was asked), ``votes`` (the number of
    volunteers per question, a dict), and ``answer`` (the fractions written as whole percentages in the ten-line
    format, questions nobody was asked left out). A fresh list of copies on every call."""
    return [ex.copy() for ex in _need().pool]


def stored_prompt() -> str | None:
    """The optimised prompt of the earlier DSPy prompt stage of this model (``results/jobs/<job>/prompts/d.txt``),
    as the harness hands it to every candidate of the model; ``None`` where there is none."""
    return _need().instructions


def proposer_lm():
    """The proposer as a ``dspy`` language model, for an optimiser's reflection or prompt model. Every call is
    counted and kept by the harness."""
    ctx = _need()
    if ctx.proposer is None:
        raise RuntimeError("the proposer is not available here (only inside the optimisation step)")
    return ctx.proposer()


def time_left() -> float:
    """Seconds left of the optimisation step (infinite outside it)."""
    ctx = _need()
    return math.inf if ctx.deadline is None else max(0.0, ctx.deadline - time.time())


def handover(program) -> None:
    """Give the harness the current best program. The last one handed over before the clock runs out is the
    candidate. Only its DSPy state is kept (instructions and examples); example galaxies are kept by id."""
    ctx = _need()
    if ctx.handover is None:
        return
    ctx.handover(program)


# --- requests ---------------------------------------------------------------------------------------------
def _is_image_field(field) -> bool:
    return isinstance(getattr(field, "annotation", None), type) and issubclass(field.annotation, dspy.Image)


class ImageAdapter(dspy.Adapter):
    """One user turn per request: the image input(s), then the instruction text, then any other input field as
    a ``name: value`` line. Each example a predictor holds comes first as a user turn of the same form and an
    assistant turn holding its answer. The whole reply is the value of the first output field.

    With no examples and an image as the only input this is the request every earlier stage sent."""

    def _turn(self, signature, values) -> list:
        parts = []
        for name, field in signature.input_fields.items():
            if _is_image_field(field) and values.get(name) is not None:
                parts += list(values[name].format())
        text = signature.instructions or ""
        rest = [f"{name}: {values[name]}" for name, field in signature.input_fields.items()
                if not _is_image_field(field) and values.get(name) is not None]
        if rest:
            text = (text + "\n\n" if text else "") + "\n".join(rest)
        return parts + [TextPart(text)]

    def format(self, signature, demos, inputs) -> Prompt:
        out_name = next(iter(signature.output_fields))
        messages = []
        for demo in demos or []:
            demo = dict(demo.items()) if hasattr(demo, "items") else dict(demo)
            if demo.get(out_name) is None or any(demo.get(n) is None for n in signature.input_fields):
                continue
            messages.append(Message.user(self._turn(signature, demo)))
            messages.append(Message.assistant([TextPart(str(demo[out_name]))]))
        messages.append(Message.user(self._turn(signature, inputs)))
        return Prompt(messages=tuple(messages), system=None)

    def parse(self, signature, completion):
        names = list(signature.output_fields)
        return {names[0]: completion, **{n: None for n in names[1:]}}


class GalaxyVotes(dspy.Signature):
    """The single call of the earlier prompt stages: an image in, the reply text out."""

    image: dspy.Image = dspy.InputField()
    answer: str = dspy.OutputField()


def _reply(predictor, out) -> str:
    name = next(iter(predictor.signature.output_fields))
    return getattr(out, name, None) or ""


def ask(predictor, image, **inputs) -> str:
    """One greedy call of ``predictor`` on ``image`` (plus any other input fields); the reply text."""
    with dspy.context(adapter=ImageAdapter()):
        return _reply(predictor, predictor(image=image, **inputs))


def ask_samples(predictor, image, n: int, temperature: float = 0.7, **inputs) -> list[str]:
    """``n`` sampled replies of one request, with the seeds the harness sets (0, 1, ..., n - 1, recorded)."""
    if not 1 <= int(n) <= 16:
        raise ValueError("between 1 and 16 sampled replies per request")
    with dspy.context(adapter=ImageAdapter()):
        out = predictor(image=image, config={"temperature": float(temperature), "n": int(n), "seed": 0}, **inputs)
    name = next(iter(predictor.signature.output_fields))
    if int(n) == 1:
        return [getattr(out, name, None) or ""]
    return [r or "" for r in getattr(out.completions, name)]


def _first_answer_token(logprobs):
    for entry in logprobs or ():
        if entry.token.strip():
            return entry
    return None


def ask_probabilities(predictor, image, options, max_tokens: int = 8, **inputs) -> dict:
    """One greedy call that also returns the model's probabilities for the first written token of the reply.

    ``options`` are the candidate answer tokens (for example ``("A", "B", "C")``; ask for a one-token answer).
    Returns ``{option: probability}``: the summed probability of the alternatives at the first non-blank token
    of the reply (among the 20 most likely) that read as that option (case and surrounding blanks ignored).
    An option outside those 20 gets 0. If none of the options is among them, every option is ``None``."""
    with dspy.context(adapter=ImageAdapter()):
        out = predictor(image=image, config={"logprobs": True, "top_logprobs": MAX_TOP_LOGPROBS,
                                             "max_tokens": int(max_tokens)}, **inputs)
    entry = _first_answer_token(getattr(out, "logprobs", None))
    found = {str(o): 0.0 for o in options}
    hit = False
    if entry is not None:
        alternatives = list(entry.top) or [entry]
        for alt in alternatives:
            word = alt.token.strip().lower()
            for o in found:
                if word == str(o).strip().lower():
                    found[o] += math.exp(alt.logprob)
                    hit = True
    return found if hit else {o: None for o in found}


# --- reading replies ----------------------------------------------------------------------------------
_NUM = r"(\d+(?:\.\d+)?)"


def _fractions(tokens: list[str]) -> list[float]:
    vals = [float(t) for t in tokens]
    as_fraction = all(v <= 1.0 for v in vals) and any("." in t for t in tokens)
    return vals if as_fraction else [v / 100.0 for v in vals]


def parse(text: str) -> list:
    """The standard parser of every earlier stage: a reply in the ten-line format -> 30 values, ``None`` where a
    line could not be read."""
    return [None if not math.isfinite(v) else float(v) for v in _parse_answer(text or "")]


def parse_question(text: str, question: str) -> list:
    """The values of one question from a reply about that question alone ("smooth=80 featured-or-disk=15
    artifact=5", with or without the question name in front); ``None`` for each value it could not read."""
    answers = QUESTIONS[question]
    whole = parse(text)[question_slice(question)]
    if all(v is not None for v in whole):
        return whole
    rest = text or ""
    named = []
    for a in answers:
        m = re.search(rf"(?<![\w.-]){re.escape(a)}[\"'*`]*\s*[=:]\s*{_NUM}", rest, flags=re.I)
        named.append(m.group(1) if m else None)
    if all(v is not None for v in named):
        return _fractions(named)
    nums = re.findall(_NUM, rest)
    if not any(v is not None for v in named) and len(nums) == len(answers):
        return _fractions(nums)
    return [None] * len(answers)


def values(per_question: dict) -> list:
    """30 values from ``{question: [k values]}``; questions not given stay without a value."""
    out = [None] * N_VALUES
    for q, vals in per_question.items():
        sl = question_slice(q)
        if len(vals) != sl.stop - sl.start:
            raise ValueError(f"{q} has {sl.stop - sl.start} answers, got {len(vals)} values")
        out[sl] = [None if v is None else float(v) for v in vals]
    return out


def mean(replies: list) -> list:
    """The plain mean, place by place, of several lists of values (repeated replies or calls), over the lists
    that have a value there; ``None`` where none has."""
    if not replies:
        return []
    n = len(replies[0])
    out = []
    for i in range(n):
        got = [r[i] for r in replies if r[i] is not None]
        out.append(sum(got) / len(got) if got else None)
    return out


def normalise(vals: list) -> list:
    """Each question's values divided by their sum, for questions whose values are all there and sum above 0."""
    out = list(vals)
    for q in QUESTIONS:
        sl = question_slice(q)
        part = out[sl]
        if all(v is not None for v in part) and sum(part) > 0:
            total = sum(part)
            out[sl] = [v / total for v in part]
    return out


def clip(vals: list) -> list:
    """Values clipped to [0, 1]; places without a value stay without one."""
    return [None if v is None else min(1.0, max(0.0, float(v))) for v in vals]


def result(vals) -> dspy.Prediction:
    """What ``Program.forward`` returns: the 30 values, each a number or ``None``."""
    vals = list(vals)
    if len(vals) != N_VALUES:
        raise ValueError(f"a program returns {N_VALUES} values, got {len(vals)}")
    out = []
    for v in vals:
        if v is None:
            out.append(None)
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"a value is a number or None, got {type(v).__name__}")
        else:
            out.append(float(v) if math.isfinite(v) else None)
    return dspy.Prediction(fractions=tuple(out))


def values_of(prediction) -> list:
    """The 30 values a program returned (``api.result``: the field ``fractions``), for a metric."""
    if hasattr(prediction, "keys") and "fractions" in prediction.keys():
        return list(prediction["fractions"])
    return list(prediction)


# --- the metric ----------------------------------------------------------------------------------------
def galaxy_rmse(example, vals) -> float:
    """The frozen scorer's RMSE for one galaxy (questions nobody was asked left out; a place without a value
    counts as 1/k, values clipped to [0, 1])."""
    sq, n = 0.0, 0
    for q in QUESTIONS:
        if (example.votes or {}).get(q, 0) < 1:
            continue
        sl = question_slice(q)
        k = sl.stop - sl.start
        for p, t in zip(vals[sl], example.fractions[sl]):
            if t is None:
                continue
            p = 1.0 / k if p is None else min(1.0, max(0.0, p))
            sq += (p - t) ** 2
            n += 1
    return math.sqrt(sq / n) if n else 0.0


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """``1 - RMSE`` of one galaxy, with feedback naming the three worst questions and the unread values; a
    ``dspy.Prediction(score=..., feedback=...)`` (usable as a number: GEPA, MIPROv2, BootstrapFewShot)."""
    vals = values_of(pred)
    rmse = galaxy_rmse(gold, vals)
    lines, worst = [], []
    for q in QUESTIONS:
        if (gold.votes or {}).get(q, 0) < 1:
            continue
        sl = question_slice(q)
        k = sl.stop - sl.start
        errs = [((1.0 / k if p is None else min(1.0, max(0.0, p))) - t) ** 2
                for p, t in zip(vals[sl], gold.fractions[sl]) if t is not None]
        if errs:
            worst.append((math.sqrt(sum(errs) / len(errs)), q))
    for err, q in sorted(worst, reverse=True)[:3]:
        sl = question_slice(q)
        said = ", ".join(f"{a}={'?' if p is None else round(100 * p)}" for a, p in zip(QUESTIONS[q], vals[sl]))
        truth = ", ".join(f"{a}={'?' if t is None else round(100 * t)}" for a, t in zip(QUESTIONS[q], gold.fractions[sl]))
        lines.append(f"{q}: answered [{said}], volunteers said [{truth}] (RMSE {err:.2f})")
    missing = sum(v is None for v in vals)
    feedback = f"RMSE {rmse:.3f} for this galaxy. Worst questions:\n" + "\n".join(lines)
    if missing:
        feedback += f"\n{missing} of 30 values could not be read from the replies; they are scored as a uniform guess."
    return dspy.Prediction(score=1.0 - rmse, feedback=feedback)
