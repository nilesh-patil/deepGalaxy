"""One request per (question, answer): 30 one-token requests per galaxy, all in parallel. Each asks for the share
of volunteers who chose that answer as a single digit 0-9. The adapter is trained with the digit
round(9 * share). The readout is the expected value over the ten digit-token probabilities, divided by 9, then
divided per question by the sum and clipped.

The 0.2303 run took about 2,300 steps of 16 pairs. At 30 pairs per galaxy, that is only about 1,200 distinct
galaxies, so training was data-starved. This file keeps the readout and changes what limits throughput:

* images are resized to 224 px, so the image costs far fewer tokens, which speeds up training and scoring;
* the instruction text is about half as long;
* batches are 32, with a higher learning rate (5e-4) to match.

The vision tower stays frozen. This isolates the effect of seeing more galaxies, separately from the
vision-training candidate.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "30 one-token digit calls with expected-value readout, tuned for throughput: 224px images, short requests, batch 32, lr 5e-4 (many more galaxies seen in 20 min)."

CONFIG = {'image_size': 224, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0005,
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


def marker(question, answer):
    return f"answer '{answer}' of question '{question}'"


def instructions(question, answer):
    answers = ", ".join(api.QUESTIONS[question])
    text = QUESTION_TEXT.get(question, question.replace("-", " ") + "?")
    return (f"SDSS galaxy image. Galaxy Zoo question: '{text}' Answers: {answers}. What share of volunteers chose "
            f"the {marker(question, answer)}? Reply with one digit 0-9 (0 none, 9 all, steps of one ninth).")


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
