"""One call per galaxy, ten-line reply, no examples in the request, and the read-out is the plain mean of several
sampled replies.

Why:
 * The adapter is trained for only 20 minutes. The given file feeds 1024 px images (4 tiles + a global image, about
   320 image tokens) plus one or two example galaxies per request. That multiplies the cost of each training pair and
   cuts the number of distinct galaxies seen. A trained model does not need examples to learn the format. Here the
   image goes in at longest edge 512 (one 64-token image; 424 px source, so little is lost) with a short instruction.
   That gives several times more training pairs in the same clock. The higher lr suits the short run.
 * RMSE rewards the conditional mean, but greedy decoding of digits gives roughly the mode. A cross-entropy-trained
   model's sampled replies come from its learned distribution, so the plain mean of several sampled replies of the
   same request approaches the mean. The samples come from ONE request (api.ask_samples), so training sees one pair
   per galaxy and no duplicated pairs.

Read-out: each reply goes through the standard parser and then a lenient line parser. Each question is divided by
its sum. The replies are averaged place by place (api.mean) and clipped. A place no reply gave stays without a
value."""

import re

import dspy

from search import program_api as api

IDEA = ("Single call, no examples, 512 px images (far more training steps in 20 min); read-out = plain mean of 5 "
        "sampled replies of one request (approaches the mean vote share instead of the greedy mode).")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 512}}, 'lr': 0.0005, 'batch_size': 16, 'warmup_steps': 30}

N_SAMPLES = 5
TEMPERATURE = 0.8

INSTRUCTIONS = ("This is an SDSS galaxy image. Galaxy Zoo volunteers answered ten questions about it. Write exactly "
                "these ten lines, each N the whole-number percentage of volunteers who chose that answer (the numbers "
                "of a line add up to 100):\n" + "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS))


def clean_line(line):
    s = line.lower().replace("_", "-").replace("%", " ").replace("can't", "cant").replace("’", "'")
    s = re.sub(r"[*#`>|]", " ", s).strip()
    s = re.sub(r"^[\s\-•\d\.\)]+(?=[a-z])", "", s)
    for q in api.QUESTIONS:
        spaced = q.replace("-", " ")
        if s.startswith(spaced):
            s = q + s[len(spaced):]
            break
    for q in api.QUESTIONS:
        if s.startswith(q):
            rest = s[len(q):].strip(" :=-\t")
            for a in api.QUESTIONS[q]:
                if "-" in a:
                    rest = rest.replace(a.replace("-", " "), a)
            rest = re.sub(r"\s*[:=]\s*", "=", rest)
            rest = rest.replace(",", " ").replace(";", " ")
            return q, rest
    return None, None


def read(text):
    vals = [api.NO_VALUE] * api.N_VALUES
    if not isinstance(text, str) or not text.strip():
        return vals
    try:
        got = api.parse(text)
        if got and len(got) == api.N_VALUES:
            vals = list(got)
    except Exception:
        pass
    for line in text.splitlines():
        q, rest = clean_line(line)
        if q is None or not rest:
            continue
        sl = api.question_slice(q)
        cur = vals[sl]
        if all(v is not None for v in cur):
            continue
        try:
            new = api.parse_question(rest, q)
        except Exception:
            continue
        vals[sl] = [c if c is not None else n for c, n in zip(cur, new)]
    return vals


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTIONS))

    def forward(self, image):
        try:
            texts = list(api.ask_samples(self.predict, image, n=N_SAMPLES, temperature=TEMPERATURE))
        except Exception:
            texts = []
        if not texts:
            try:
                texts = [api.ask(self.predict, image)]
            except Exception:
                texts = []
        replies = [api.normalise(read(t)) for t in texts if isinstance(t, str)]
        if not replies:
            return api.result([api.NO_VALUE] * api.N_VALUES)
        return api.result(api.clip(api.mean(replies)))


def shares(question, fractions):
    """The volunteers' shares of one question; equal shares when nobody was asked it (fractions None)."""
    values = list(fractions)[api.question_slice(question)]
    k = len(api.QUESTIONS[question])
    if any(v is None for v in values):
        return [1.0 / k] * k
    values = [min(1.0, max(0.0, float(v))) for v in values]
    total = sum(values)
    return [v / total for v in values] if total > 0 else [1.0 / k] * k


def target_reply(request_text, fractions):
    """Every request of this program asks for the ten-line reply, so the target is always the same ten lines,
    "<question>: <answer>=N <answer>=N ..." in the order of api.QUESTIONS. N is the volunteers' percentage for that
    answer rounded to a whole number. A question nobody was asked for this galaxy (its fractions are None) gets equal
    shares: 100/k for each of its k answers, rounded. request_text is not needed (there is only one kind of
    request)."""
    lines = []
    for q in api.QUESTIONS:
        parts = [a + "=" + str(int(round(100 * s))) for a, s in zip(api.QUESTIONS[q], shares(q, fractions))]
        lines.append(q + ": " + " ".join(parts))
    return "\n".join(lines)
