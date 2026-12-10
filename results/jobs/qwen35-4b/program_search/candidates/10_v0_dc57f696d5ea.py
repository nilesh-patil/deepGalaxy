"""Per-question lettered multiple choice, all ten questions asked, the vote fractions read from the model's
first-token probabilities over the answer letters and divided by their sum (the readout of the best candidate so
far). The answer letters and the reply rule sit in their own input field, so an optimiser can only rewrite the
question text. The optimiser is MIPROv2 in its zero-shot form: the proposer model proposes several rewrites of
each question's text, and a Bayesian search over combinations, scored on minibatches of a pool hold-out, picks
the best. This replaces the reflective rewriting of GEPA. It runs in a background thread so the step hands over
in time. If it has not finished, the seed program stays the candidate."""

import random
import string
import threading

import dspy

from search import program_api as api

IDEA = "Letter-probability readout (all ten) whose question texts are chosen by MIPROv2 zero-shot instruction search; letters and reply rule fixed in a separate input field."

LETTERS = string.ascii_uppercase

SIG = api.GalaxyVotes.append("choices", dspy.InputField(desc="the answers to choose from"), type_=str)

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
    lines = ["The answers:"]
    for letter, answer in zip(LETTERS, api.QUESTIONS[question]):
        lines.append(f"{letter}) {answer}")
    lines.append("Think of one volunteer picked at random. Reply with only the single capital letter of the "
                 "answer that volunteer gave, nothing else.")
    return "\n".join(lines)


CHOICES = {q: choices_text(q) for q in api.QUESTIONS}


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(SIG.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found = {}
        for q, answers in api.QUESTIONS.items():
            letters = list(LETTERS[:len(answers)])
            probs = api.ask_probabilities(self.ask[q], image, letters, max_tokens=4, choices=CHOICES[q])
            found[q] = [probs.get(letter) for letter in letters]
        return api.result(api.clip(api.normalise(api.values(found))))


def optimise(program):
    api.handover(program)
    if api.time_left() < 600:
        return program  # the short trial: too little time for a search worth handing over
    pool = api.pool()
    random.Random(0).shuffle(pool)
    n_val = min(30, max(4, len(pool) // 4))
    valset = pool[:n_val]
    trainset = pool[n_val:n_val + 200]
    box = {}

    def work():
        settings = dict(
            trainset=trainset,
            valset=valset,
            num_trials=16,
            max_bootstrapped_demos=0,
            max_labeled_demos=0,
            minibatch=True,
            minibatch_size=min(16, len(valset)),
            minibatch_full_eval_steps=5,
            program_aware_proposer=False,
            data_aware_proposer=False,
            tip_aware_proposer=True,
            fewshot_aware_proposer=False,
        )
        try:
            tuner = dspy.MIPROv2(
                metric=api.metric,
                prompt_model=api.proposer_lm(),
                task_model=api.lm(),
                auto=None,
                num_candidates=4,
                max_bootstrapped_demos=0,
                max_labeled_demos=0,
                num_threads=16,
                track_stats=False,
                seed=0,
                verbose=False,
            )
            try:
                box["best"] = tuner.compile(program.deepcopy(), requires_permission_to_run=False, **settings)
            except TypeError:
                box["best"] = tuner.compile(program.deepcopy(), **settings)
        except Exception as err:  # the seed program stays the candidate
            box["error"] = err

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(timeout=max(1.0, min(api.time_left() - 20, 1e6)))
    if "best" in box:
        api.handover(box["best"])
        return box["best"]
    return program
