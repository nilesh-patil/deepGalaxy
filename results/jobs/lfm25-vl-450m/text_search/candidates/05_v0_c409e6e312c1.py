"""One request per (question, answer): 30 short requests per galaxy, all in parallel. Each asks for the share of
volunteers who chose that answer as a single digit 0-9 (k/9 of the volunteers). The adapter is trained with the
digit round(9 * share) as the target, which amounts to classifying over ten bins.

At scoring time the program does not read the written digit. It reads the model's probabilities for the ten
digit tokens and takes the expected value over them. A question's values are then divided by their sum and
clipped.

The program is the same as the one that scored 0.2303. Only the config changes. The vision tower is trained too
(train_vision), with a larger LoRA (rank 32) and batch 16. Bars, spiral arms and edge-on disks are small, faint
structures that a frozen general-purpose vision encoder may not separate. The images stay at native size, so the
scoring time stays the known ~890 s.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "30 one-token digit calls with expected-value readout (the 0.2303 program), adapter now also trains the vision tower with LoRA rank 32."

CONFIG = {'lora_rank': 32, 'lora_layers': 'all', 'train_vision': True, 'lr': 0.0003, 'batch_size': 16,
          'augment': 'flip_rot90', 'warmup_steps': 30}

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


def marker(question, answer):
    return f"answer '{answer}' of question '{question}'"


def instructions(question, answer):
    answers = ", ".join(api.QUESTIONS[question])
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{text}' The answers were: {answers}. Estimate what share of the volunteers chose the "
            f"{marker(question, answer)}. Reply with a single digit from 0 to 9: 0 means none of them, 9 means "
            "all of them, each step is one ninth of the volunteers.")


def key(question, answer):
    return question + "|" + answer


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.rate = {key(q, a): dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q, a)))
                     for q, a in api.ANSWERS}

    def forward(self, image):
        lm = api.lm()

        def run(qa):
            q, a = qa
            with dspy.context(lm=lm):
                try:
                    probs = api.ask_probabilities(self.rate[key(q, a)], image, DIGITS, max_tokens=2)
                except Exception:
                    return qa, api.NO_VALUE
            ps = [(int(o), float(probs.get(o) or 0.0)) for o in DIGITS]
            total = sum(p for _, p in ps)
            if total <= 0:
                return qa, api.NO_VALUE
            return qa, sum(d * p for d, p in ps) / (9 * total)

        with ThreadPoolExecutor(max_workers=16) as ex:
            got = dict(ex.map(run, list(api.ANSWERS)))
        per_q = {q: [got[(q, a)] for a in api.QUESTIONS[q]] for q in api.QUESTIONS}
        return api.result(api.clip(api.normalise(api.values(per_q))))


def target_reply(request_text, fractions):
    """The single digit this program's request asks for. The request names one (question, answer) pair by the
    phrase "answer '<answer>' of question '<question>'", and the digit is round(9 * share), where share is that
    answer's vote fraction among the question's answers (clipped to [0, 1] and divided by the question's sum).
    A question nobody was asked for this galaxy (its fractions are None) gets equal shares: the digit
    round(9 / k), with k the question's number of answers. A request that names no pair (none here) gets the
    digit of equal shares of the first question."""
    found = None
    for q, a in api.ANSWERS:
        if marker(q, a) in request_text:
            found = (q, a)
            break
    if found is None:
        q = api.FIRST_QUESTION
        return str(int(round(9 / len(api.QUESTIONS[q]))))
    q, a = found
    values = fractions[api.question_slice(q)]
    k = len(api.QUESTIONS[q])
    if any(v is None for v in values):
        share = 1.0 / k
    else:
        values = [min(1.0, max(0.0, v)) for v in values]
        total = sum(values)
        share = values[api.QUESTIONS[q].index(a)] / total if total > 0 else 1.0 / k
    return str(int(round(9 * share)))
