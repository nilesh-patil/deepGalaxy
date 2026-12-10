"""One request per galaxy: the image, then the general ten-line instruction (api.SEED_INSTRUCTIONS). The model
answers it five times: once greedily and four times sampled (temperature 0.9, seeds set by the harness). Each reply
is read with the standard parser, each question's values are divided by their sum and clipped. The five lists are
then averaged with a plain mean, place by place, then divided by their sum per question again and clipped.

Why: after fine-tuning with cross-entropy on the written percentages, the model's reply distribution approximates
the spread of plausible vote shares for the image. The greedy reply picks the single most likely number. The mean
of several replies estimates the expected share instead, and RMSE rewards the expected share.

No optimisation step. No examples. The program carries no numbers of its own. A question that no reply read stays
without a value."""

import dspy

from search import program_api as api

IDEA = "Single ten-line call, plain mean of greedy + 4 sampled replies (T=0.9) to approximate the expected vote share after fine-tuning."

N_SAMPLES = 4
TEMPERATURE = 0.9

CONFIG = {'lora_rank': 32, 'lora_layers': 'all', 'lr': 0.0003, 'augment': 'flip_rot90', 'warmup_steps': 30}


def read(text):
    return api.clip(api.normalise(api.parse(text)))


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(api.SEED_INSTRUCTIONS))

    def forward(self, image):
        replies = [api.ask(self.predict, image)]
        try:
            replies += list(api.ask_samples(self.predict, image, n=N_SAMPLES, temperature=TEMPERATURE))
        except Exception:
            pass
        vals = api.mean([read(r) for r in replies])
        return api.result(api.clip(api.normalise(vals)))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    vals = list(fractions[api.question_slice(question)])
    k = len(api.QUESTIONS[question])
    if any(v is None for v in vals):
        return [1.0 / k] * k
    vals = [min(1.0, max(0.0, float(v))) for v in vals]
    total = sum(vals)
    return [v / total for v in vals] if total > 0 else [1.0 / k] * k


def line(question, fractions):
    return question + ": " + " ".join(a + "=" + str(int(round(100 * v)))
                                      for a, v in zip(api.QUESTIONS[question], shares(question, fractions)))


def target_reply(request_text, fractions):
    """Every request of this program, greedy or sampled, is the same ten-line request. So the target is always the
    ten lines "<question>: <answer>=N ..." in the order of api.QUESTIONS, where N is the volunteers' percentage
    rounded to a whole number. A question nobody was asked for this galaxy (its fractions are None) gets equal
    shares: 100 split evenly and rounded, e.g. 33 33 33 or 50 50."""
    return "\n".join(line(q, fractions) for q in api.QUESTIONS)
