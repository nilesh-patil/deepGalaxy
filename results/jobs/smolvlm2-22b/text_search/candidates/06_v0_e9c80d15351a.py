"""One call per galaxy. At 384 px a galaxy is a 9x9 grid of visual tokens, and its centre covers only a few of
them. At 768 px the processor splits the image into 2x2 tiles plus a global view, which gives the central
structure (bars, bulges, arms) about five times the tokens. Only a single-call program can afford that at
scoring time.

The reply is a compact table: ten lines, one per question in the order of api.QUESTIONS. Each line gives the
shares of the question's answers as digits from 0 (none of those asked) to 9 (all), separated by spaces, or "-"
when nobody would have been asked the question. This keeps the target short: about 60 tokens instead of the
ten-line named format that ran out of memory at this resolution. Gradient checkpointing keeps a batch of 8 within
24 GB.

Each line is read as digit/9. A question's values are divided by their sum and clipped. A "-" line, an unreadable
line or a missing line stays without a value."""

import dspy

from search import program_api as api

IDEA = ("One greedy call at 768 px (2x2 tiles + global, ~5x visual tokens on the galaxy) writing a compact "
        "ten-line digit table (0-9 shares, '-' if not asked); grad checkpointing, rank 32.")

CONFIG = {'processor_kwargs': {'size': {'longest_edge': 768}}, 'lora_rank': 32, 'lr': 0.0003, 'batch_size': 8,
          'grad_accum': 1, 'grad_checkpoint': True, 'augment': 'flip_rot90', 'warmup_steps': 20}


def table_spec():
    return "\n".join(q + ": " + " ".join(api.QUESTIONS[q]) for q in api.QUESTIONS)


INSTRUCTION = ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers answered "
               "questions about its shape; a later question was asked only of volunteers whose earlier answer led "
               "to it. Reply with exactly ten lines, one per question in the order below. On each line, write for "
               "each answer (in the order given) how many of the volunteers asked chose it, as one digit from 0 "
               "(none) to 9 (all), separated by spaces. Write - alone on the line of a question nobody would have "
               "been asked. Write nothing else. Questions and answers:\n")


def read_table(text):
    """Ten lines in question order; a line of exactly k single digits gives digit/9 per answer, anything else
    (including '-') gives no value."""
    vals = [api.NO_VALUE] * api.N_VALUES
    lines = [ln.strip() for ln in str(text or "").strip().splitlines() if ln.strip()]
    for q, line in zip(api.QUESTIONS, lines):
        if ":" in line:
            line = line.split(":", 1)[1].strip()
        toks = line.split()
        if len(toks) == len(api.QUESTIONS[q]) and all(len(t) == 1 and t.isdigit() for t in toks):
            vals[api.question_slice(q)] = [int(t) / 9.0 for t in toks]
    return vals


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(api.GalaxyVotes.with_instructions(INSTRUCTION + table_spec()))

    def forward(self, image):
        try:
            reply = api.ask(self.predict, image)
        except Exception:
            reply = ""
        return api.result(api.clip(api.normalise(api.clip(read_table(reply)))))


def shares(question, fractions):
    """The volunteers' shares of one question (clipped, divided by their sum); None when nobody was asked it."""
    values = list(fractions[api.question_slice(question)])
    if not values or any(v is None for v in values):
        return None
    values = [min(1.0, max(0.0, float(v))) for v in values]
    total = sum(values)
    if total <= 0:
        return None
    return [v / total for v in values]


def target_reply(request_text, fractions):
    """There is one kind of request, so request_text is not needed. The target is ten lines, one per question
    in the order of api.QUESTIONS: the digits round(9 x share) of that question's answers in their order,
    separated by spaces (0 = none of those asked, 9 = all). A question nobody was asked (its fractions are
    None) gets a line holding only "-"."""
    lines = []
    for q in api.QUESTIONS:
        s = shares(q, fractions)
        lines.append("-" if s is None else " ".join(str(int(round(9 * v))) for v in s))
    return "\n".join(lines)
