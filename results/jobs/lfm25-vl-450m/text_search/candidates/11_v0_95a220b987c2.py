"""One request per (question, answer): 30 one-token requests per galaxy, all in parallel. Each asks for the share
of volunteers who chose that answer as a single digit 0-9 (ninths). The readout is the expected value over the
ten digit-token probabilities, divided by 9, then divided per question by the sum and clipped.

Moving from native size to 224 px cost no accuracy (0.2303 -> 0.2296) and gave 1.5 times the training pairs, so
training is limited by throughput, not by image detail. Classic Galaxy Zoo CNNs work on crops of about 70 px of
the galaxy, and 160 px of the whole frame keeps a similar scale. This file goes further in the same direction:

* images resized to 160 px (fewer image tokens per pair and per scoring call);
* the shortest request that still names the pair, since the fine-tuned model does not need prose;
* batch 48 with lr 6e-4.
"""

from concurrent.futures import ThreadPoolExecutor

import dspy

from search import program_api as api

IDEA = "The 30-digit expected-value program pushed for throughput: 160px images, minimal request text, batch 48, lr 6e-4 (more distinct galaxies in 20 min)."

CONFIG = {'image_size': 160, 'lora_rank': 16, 'lora_layers': 'all', 'train_vision': False, 'lr': 0.0006,
          'batch_size': 48, 'augment': 'flip_rot90', 'warmup_steps': 60}

DIGITS = [str(d) for d in range(10)]


def marker(question, answer):
    return f"answer '{answer}' of question '{question}'"


def instructions(question, answer):
    answers = ", ".join(api.QUESTIONS[question])
    return (f"Galaxy Zoo ({answers}). Volunteers choosing the {marker(question, answer)}, in ninths: one digit 0-9.")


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
