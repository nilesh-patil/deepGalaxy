"""Two kinds of call per galaxy, combined by a plain mean of calls.

(1) One greedy call with the stored stage-d prompt: all 30 values (standard parser, normalised per question).
(2) For each question at the top of the tree (at most twenty answers), one shared yes/no predictor. The
candidate answer arrives as an input field, so each question has a single instruction. There is one call per
answer, read as the expected value over the yes/no answer tokens and normalised per question.

GEPA, with the proposer as reflection model and api.metric's feedback, rewrites the few instructions on the
program pool. The budget is kept small: earlier GEPA runs on many calls per galaxy ran out of time before
handing anything over. The zero-shot program is handed over first. The program takes the plain mean of the
two readings, then normalises per question and clips. Unread places stay empty."""

import random

import dspy

from search import program_api as api

IDEA = "Stored full reply averaged with per-answer yes/no probabilities from one shared predictor per question (answer as input field); GEPA rewrites those few instructions with a budget that finishes in time."

MAX_ANSWER_CALLS = 20
YES_NO = {"yes": 1, "Yes": 1, "no": 0, "No": 0}
OPTIONS = list(YES_NO)
AFIELD = "candidate_answer"

QTEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk, or does it have features "
                          "or a disk, or is it a star or image artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge, compared with the rest of the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "edge-on-bulge": "Does the edge-on galaxy have a bulge at its centre? If so, what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "merging": "Is the galaxy merging or disturbed?",
}

AHINT = {
    "smooth-or-featured::smooth": "smooth and rounded, no features",
    "smooth-or-featured::featured-or-disk": "shows features or a disk such as arms, a bar, clumps or an edge-on disk",
    "smooth-or-featured::artifact": "a star or image artifact, not a galaxy",
    "disk-edge-on::yes": "yes, it is a flat disk seen exactly edge-on, a thin streak of light",
    "disk-edge-on::no": "no, it is not seen edge-on",
    "has-spiral-arms::yes": "yes, spiral arms are visible",
    "has-spiral-arms::no": "no, there are no spiral arms",
    "bar::yes": "yes, a straight bar runs through the centre",
    "bar::no": "no, there is no bar",
}


def tree_order():
    order, todo = [], [api.FIRST_QUESTION]
    while todo:
        q = todo.pop(0)
        if q in order or q not in api.QUESTIONS:
            continue
        order.append(q)
        for a in api.QUESTIONS[q]:
            todo += list(api.FOLLOW_UP.get((q, a), ()))
    return order + [q for q in api.QUESTIONS if q not in order]


def chosen_questions():
    out, total = [], 0
    for q in tree_order():
        k = len(api.QUESTIONS[q])
        if total + k > MAX_ANSWER_CALLS:
            continue
        out.append(q)
        total += k
    return out


def key(q, a):
    return q + "::" + a


def answer_text(q, a):
    hint = AHINT.get(key(q, a))
    return f"'{a}'" + (f" ({hint})" if hint else "")


def question_instructions(q):
    answers = ", ".join(api.QUESTIONS[q])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "
            f"They were asked: {QTEXT.get(q, q)} The possible answers were: {answers}. The candidate_answer line "
            "names one of these answers. Looking at this particular galaxy, would a typical volunteer choose the "
            "candidate answer? Reply with yes or no and nothing else.")


def judge_signature(q):
    sig = api.GalaxyVotes.append(AFIELD, dspy.InputField(desc="one possible answer to the question"), type_=str)
    return sig.with_instructions(question_instructions(q))


def table_of(reply):
    t = reply if isinstance(reply, dict) else {}
    for name in ("probabilities", "probs"):
        if isinstance(t.get(name), dict):
            t = t[name]
    return t


def number(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def expected(reply, scale):
    t = table_of(reply)
    num, den = 0.0, 0.0
    for option, value in scale.items():
        p = number(t.get(option))
        if p is None or p < 0:
            continue
        num += p * value
        den += p
    return num / den if den > 0 else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        prompt = api.stored_prompt()
        if prompt is None:
            prompt = api.SEED_INSTRUCTIONS
        self.full = dspy.Predict(api.GalaxyVotes.with_instructions(prompt))
        self.questions = chosen_questions()
        self.judge = {q: dspy.Predict(judge_signature(q)) for q in self.questions}

    def forward(self, image):
        whole = api.normalise(api.parse(api.ask(self.full, image)))
        found = {}
        for q in self.questions:
            found[q] = [expected(api.ask_probabilities(self.judge[q], image, OPTIONS, max_tokens=2,
                                                       **{AFIELD: answer_text(q, a)}), YES_NO)
                        for a in api.QUESTIONS[q]]
        per_answer = api.normalise(api.values(found))
        return api.result(api.clip(api.normalise(api.mean([whole, per_answer]))))


def optimise(program):
    api.handover(program)
    try:
        pool = api.pool()
        random.Random(0).shuffle(pool)
        short = api.time_left() < 600
        n_hold = min(8, max(3, len(pool) // 4))
        heldout = pool[:n_hold]
        trainset = pool[n_hold:n_hold + 60]
        optimizer = dspy.GEPA(
            metric=api.metric,
            reflection_lm=api.proposer_lm(),
            max_metric_calls=14 if short else 80,
            reflection_minibatch_size=3,
            num_threads=8,
            track_stats=False,
            seed=0,
        )
        best = optimizer.compile(program, trainset=trainset, valset=heldout)
        api.handover(best)
        return best
    except Exception:
        return program


# --- added for variant B (by hand, before the search; nothing above this line changed) ---------------------------
import random as _b_random

# The config of the text-route round the model's stage b adapter came from (the config of round 1 of the config search (stage b's round); fields of variant B only).
CONFIG = {'image_size': 448, 'processor_kwargs': {}, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0002, 'batch_size': 8, 'grad_accum': 1, 'grad_checkpoint': False, 'augment': 'flip_rot90', 'warmup_steps': 20, 'weight_decay': 0.0, 'seed': 0}


def _b_shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def _b_line(question, fractions):
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], _b_shares(question, fractions)))


def _b_ten_lines(fractions):
    return "\n".join(_b_line(q, fractions) for q in api.QUESTIONS)


def _b_draw(request_text, question, fractions, shares):
    """One answer index drawn from ``shares`` with a generator seeded by the request text and the question's
    fractions: the same request and fractions always give the same draw; over many galaxies the answers come
    out in the volunteers' proportions."""
    seed = request_text + "|" + question + "|" + repr([None if v is None else round(v, 6)
                                                       for v in fractions[api.question_slice(question)]])
    u = _b_random.Random(seed).random()
    total = 0.0
    for i, s in enumerate(shares):
        total += s
        if u < total:
            return i
    return len(shares) - 1


# A passage of each question's instruction (as saved in program.json) found in no other instruction: it tells
# which question a request asks.
_B_MARKS = {
    'smooth-or-featured': ' as shown to Galaxy Zoo volunteers. They were asked: Is the ',
    'how-rounded': 'You will see a galaxy image from the Sloan Digital Sky Surve',
    'disk-edge-on': 'You will see a color (gri composite) image of a galaxy from ',
    'something-odd': 'You will see an image of a galaxy from the Sloan Digital Sky',
    'bulge-shape': 'urvey, as shown to Galaxy Zoo volunteers. They were asked: b',
    'bar': 'shown to Galaxy Zoo volunteers. They were asked: Is there a ',
    'has-spiral-arms': 'shown to Galaxy Zoo volunteers. They were asked: Is there an',
    'spiral-winding': 'urvey, as shown to Galaxy Zoo volunteers. They were asked: H',
}


def _b_question(request_text):
    found = [q for q, mark in _B_MARKS.items() if mark in request_text]
    return found[0] if len(found) == 1 else None


def target_reply(request_text, fractions):
    """A yes/no request (one question and one candidate answer, read from the probabilities of yes and no) gets
    "yes" or "no": yes with probability equal to the volunteers' share for that answer, with a draw fixed by the
    request text and the fractions (so over many galaxies the share of "yes" is the volunteers' share, which is
    what the probability readout reads). A question nobody was asked for this galaxy (fractions None) uses equal
    shares. The question is told by a passage of the request's instruction and the answer by the quoted name on
    its candidate_answer line. The full-reply request (and any request of no known question) gets the ten lines
    "<question>: <answer>=N ..." (whole percentages, equal shares where nobody was asked)."""
    question = _b_question(request_text)
    tail = request_text.rpartition("candidate_answer: '")[2]
    answer = tail.partition("'")[0] if "candidate_answer: '" in request_text else None
    if question is None or answer not in api.QUESTIONS[question]:
        return _b_ten_lines(fractions)
    share = _b_shares(question, fractions)[api.QUESTIONS[question].index(answer)]
    return "yes" if _b_draw(request_text, question, fractions, [share, 1.0 - share]) == 0 else "no"
