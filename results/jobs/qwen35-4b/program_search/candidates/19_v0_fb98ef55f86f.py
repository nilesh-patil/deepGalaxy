"""One call per question, all ten asked. The model replies with a plain word that stands for an answer (smooth /
disk / star, yes / no, tight / medium / loose, ...), not an option letter, so it need not map a letter back to
its meaning. The value of an answer is the model's probability that the first written token is that answer's
word: the expected value over answer tokens. The lower-case and capitalised spellings of the word count as the
same answer, as the joint-option readout of an earlier candidate summed options giving the same answer. Each
question is then divided by its sum and clipped. Where two answers of a question would share a word, the question
falls back to letters.

The earlier word-readout file was too slow to score, likely because per-question GEPA wrote long texts. Here the
words and reply rule sit in a fixed input field, and whole-program GEPA (short chained runs, the approach of the
best candidate so far) rewrites only the question texts. A rewrite is kept only while the total instruction
length stays under a guard."""

import random
import string

import dspy

from search import program_api as api

IDEA = "Answer-word first-token probability readout (both casings of a word count as that answer), all ten questions; chained whole-program GEPA on the question texts with a length guard."

LETTERS = string.ascii_uppercase
LENGTH_FACTOR = 1.6

SIG = api.GalaxyVotes.append("choices", dspy.InputField(desc="the answers to choose from"), type_=str)

OVERRIDES = {
    "featured-or-disk": "disk",
    "artifact": "star",
    "dominant": "big",
    "obvious": "clear",
    "just-noticeable": "small",
    "in-between": "oval",
    "cigar-shaped": "long",
    "cigar": "long",
    "completely-round": "round",
    "no-bulge": "none",
    "more-than-4": "more",
    "cant-tell": "unsure",
}


def reply_words(question):
    answers = api.QUESTIONS[question]
    words = [OVERRIDES.get(a, a.split("-")[0].lower()) for a in answers]
    if len(set(words)) < len(words) or not all(words):
        return list(LETTERS[:len(answers)])
    return words


WORDS = {q: reply_words(q) for q in api.QUESTIONS}


def spellings(word):
    forms = [word]
    if word.capitalize() != word:
        forms.append(word.capitalize())
    return forms


OPTIONS = {q: [f for w in WORDS[q] for f in spellings(w)] for q in api.QUESTIONS}

PARENTS = {}
for parent_answer, follow_ups in api.FOLLOW_UP.items():
    for follow_up in follow_ups:
        PARENTS.setdefault(follow_up, []).append(parent_answer)

HINTS = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no sign of a disk or features, does it show features or a disk, or is the image a star or artifact?",
    "disk-edge-on": "Could this be a disk viewed edge-on (a thin line or flat ellipse seen from the side)?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar (a straight elongated feature) through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd (a ring, lens, disturbance, dust lane, irregular shape, merger, overlapping object)?",
    "how-rounded": "How rounded is the galaxy: completely round, in between, or cigar-shaped?",
    "bulge-shape": "Seen edge-on, does the galaxy have a bulge at its centre, and if so what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def instructions(question):
    lines = [
        "This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers, members of the "
        "public looking at this same small image, were asked a question about it. Volunteers often disagree, "
        "especially for faint, small or ambiguous galaxies.",
        f"Question '{question}': " + HINTS.get(question, question.replace("-", " ") + "?"),
    ]
    if PARENTS.get(question):
        reached = " or ".join(f"'{a}' to '{q}'" for q, a in PARENTS[question])
        lines.append(f"This question was only asked of volunteers who had answered {reached}; answer as one of "
                     "those volunteers would.")
    return "\n".join(lines)


def choices_text(question):
    words = WORDS[question]
    lines = ["The answers, each with the word that stands for it:"]
    for word, answer in zip(words, api.QUESTIONS[question]):
        lines.append(f"{word}: the answer '{answer}'")
    lines.append("Think of one volunteer picked at random. Reply with only the word of the answer that volunteer "
                 "gave (one of: " + ", ".join(words) + "), exactly as written, nothing else.")
    return "\n".join(lines)


CHOICES = {q: choices_text(q) for q in api.QUESTIONS}


def read(predictor, image, question):
    probs = api.ask_probabilities(predictor, image, list(OPTIONS[question]), max_tokens=4,
                                  choices=CHOICES[question])
    vals = []
    for word in WORDS[question]:
        found = [probs.get(f) for f in spellings(word)]
        found = [p for p in found if p is not None]
        vals.append(sum(found) if found else api.NO_VALUE)  # probability that the reply writes this answer
    return vals


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(SIG.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {q: read(self.ask[q], image, q) for q in api.QUESTIONS}
        return api.result(api.clip(api.normalise(api.values(found))))


def instruction_length(program):
    return sum(len(p.signature.instructions) for _, p in program.named_predictors())


def optimise(program):
    api.handover(program)
    pool = api.pool()
    random.Random(0).shuffle(pool)
    n_val = min(24, max(3, len(pool) // 4))
    valset = pool[:n_val]
    trainset = pool[n_val:n_val + 300]
    limit = LENGTH_FACTOR * instruction_length(program)
    best = program
    run = 0
    while api.time_left() > 200:
        run += 1
        try:
            gepa = dspy.GEPA(
                metric=api.metric,
                reflection_lm=api.proposer_lm(),
                max_metric_calls=n_val + 60,
                reflection_minibatch_size=3,
                num_threads=16,
                track_stats=False,
                seed=run,
            )
            found = gepa.compile(best, trainset=trainset, valset=valset)
        except Exception:
            break
        if instruction_length(found) <= limit:
            best = found
            api.handover(best)
    return best
