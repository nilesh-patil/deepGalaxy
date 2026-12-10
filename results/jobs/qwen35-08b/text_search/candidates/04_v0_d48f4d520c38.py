"""One call per answer, walking the question tree. A shared predictor gets the question and one candidate
answer as input fields and replies with one letter on a percentage scale: A means 0 percent, B 10 percent, ...,
K 100 percent of volunteers chose that answer.

The model is trained on the letter of the volunteers' true share, rounded to the nearest ten percent. The
labels are deterministic and carry little noise. Cross-entropy then makes the letter probabilities a
distribution over the share, and the expected value over those probabilities estimates its mean, which is what
RMSE rewards.

Each answer's value is the expected percentage over the scale-letter probabilities, turned into a fraction,
then normalised per question and clipped. Follow-up questions are asked for an answer whose value is above zero
or unread. Under the stand-in a 0 percent answer is not followed, so almost every training request is about a
question that volunteers were asked. Images are kept small so that the 30 short calls per galaxy finish in
time. Nothing is fitted. Unread places stay empty."""

import re
import string

import dspy

from search import program_api as api

IDEA = "Per-answer percentage-scale letter (A=0%..K=100%) trained on binned true shares; expected value over the letter probabilities estimates the mean share; small images keep ~30 calls/galaxy fast."

CONFIG = {'image_size': 224, 'lora_rank': 16, 'batch_size': 32, 'lr': 0.0003, 'augment': 'flip_rot90'}

QFIELD = "gz_question"
AFIELD = "gz_answer"
STEPS = 10
SCALE = [string.ascii_uppercase[i] for i in range(STEPS + 1)]

QTEXT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, or does it have features or a disk, or is it a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar through the centre?",
    "bulge-size": "How prominent is the central bulge?",
    "something-odd": "Is there anything odd about the galaxy?",
    "how-rounded": "How rounded is the smooth galaxy?",
    "bulge-shape": "Does the edge-on galaxy have a bulge, and what shape?",
    "spiral-winding": "How tightly wound are the spiral arms?",
    "spiral-arm-count": "How many spiral arms are there?",
}

INSTRUCTIONS = ("This is an image of a galaxy from the Sloan Digital Sky Survey, as shown to Galaxy Zoo volunteers. "
                "The gz_question line names one question they were asked and the gz_answer line one of its answers. "
                "Estimate what percentage of volunteers chose that answer for this galaxy and reply with a single "
                "letter on this scale: " + ", ".join(SCALE[i] + "=" + str(i * 100 // STEPS) + "%" for i in range(STEPS + 1))
                + ". Reply with the letter only.")


def question_text(q):
    return q + " (" + QTEXT.get(q, q.replace("-", " ")) + ")"


def signature():
    sig = api.GalaxyVotes.append(QFIELD, dspy.InputField(desc="the question asked"), type_=str)
    sig = sig.append(AFIELD, dspy.InputField(desc="one of its answers"), type_=str)
    return sig.with_instructions(INSTRUCTIONS)


def reachable():
    seen, todo = [], [api.FIRST_QUESTION]
    while todo:
        q = todo.pop(0)
        if q in seen or q not in api.QUESTIONS:
            continue
        seen.append(q)
        for a in api.QUESTIONS[q]:
            todo += list(api.FOLLOW_UP.get((q, a), ()))
    return seen


def table_of(reply):
    t = reply if isinstance(reply, dict) else {}
    for name in ("probabilities", "probs"):
        if isinstance(t.get(name), dict):
            t = t[name]
    return t


def number(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
        return float(v)
    return None


def expected_fraction(reply):
    """Expected percentage over the scale letters' probabilities, turned into a fraction; None if none was read."""
    t = table_of(reply)
    num, den = 0.0, 0.0
    for i, letter in enumerate(SCALE):
        p = number(t.get(letter))
        if p is None:
            continue
        num += p * (i * 100 / STEPS)
        den += p
    return (num / den) / 100 if den > 0 else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.judge = dspy.Predict(signature())
        seen = reachable()
        self.roots = [api.FIRST_QUESTION] + [q for q in api.QUESTIONS if q not in seen]

    def forward(self, image):
        found, asked, todo = {}, set(), list(self.roots)
        while todo:
            q = todo.pop(0)
            if q in asked or q not in api.QUESTIONS:
                continue
            asked.add(q)
            vals = []
            for a in api.QUESTIONS[q]:
                reply = api.ask_probabilities(self.judge, image, SCALE, max_tokens=2,
                                              **{QFIELD: question_text(q), AFIELD: a})
                vals.append(expected_fraction(reply))
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:
                    todo += [f for f in api.FOLLOW_UP.get((q, a), ()) if f not in asked]
        return api.result(api.clip(api.normalise(api.values(found))))


# --- training target -----------------------------------------------------------------------------------------

def share_of(question, answer, fractions):
    values = fractions[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return 1.0 / k
    values = [min(1.0, max(0.0, v)) for v in values]
    total = sum(values)
    if total <= 0:
        return 1.0 / k
    return values[api.QUESTIONS[question].index(answer)] / total


def target_reply(request_text, fractions):
    """The reply is one scale letter (A=0%, B=10%, ..., K=100%) for the answer named on the request's last
    "gz_answer:" line of the question named on its last "gz_question:" line. It is the volunteers' share for
    that answer (fractions clipped to [0, 1] and divided by the question's sum), rounded to the nearest ten
    percent. For a question nobody was asked for this galaxy (fractions None), or whose fractions sum to 0, the
    share is 1/k (k answers) and is written the same way. A request naming no known question and answer gets
    "A"."""
    qs = re.findall(r"gz_question: ([A-Za-z0-9_-]+)", request_text)
    ans = re.findall(r"gz_answer: ([A-Za-z0-9_-]+)", request_text)
    q = qs[-1] if qs else None
    a = ans[-1] if ans else None
    if q not in api.QUESTIONS or a not in api.QUESTIONS[q]:
        return SCALE[0]
    step = int(STEPS * share_of(q, a, fractions) + 0.5)
    return SCALE[min(STEPS, max(0, step))]
