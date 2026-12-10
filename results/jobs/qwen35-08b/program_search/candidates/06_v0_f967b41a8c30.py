"""One short call per question walking the tree (at most four per galaxy). Each reply is a single answer word,
read as the model's normalised probabilities for the answer tokens. MIPROv2 (zero-shot: no demos) proposes
and searches instruction text for every question's predictor on the program pool, with api.metric, using the
proposer model for the instructions. The zero-shot program is handed over first, so a timeout or an
optimiser error still leaves a valid candidate."""

import random

import dspy

from search import program_api as api

IDEA = "Answer-token probabilities per question (tree walk, max 4 calls) with instructions searched by zero-shot MIPROv2 on the pool."

GATE = 0.2
MAX_CALLS = 4

ABOUT = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded with no features (smooth), does it show any "
                          "features such as a disk, arms, a bar or clumps (featured-or-disk), or is it a star or "
                          "image artifact rather than a galaxy (artifact)?",
    "disk-edge-on": "Is the galaxy a flat disk seen exactly edge-on, a thin streak of light (yes), or not (no)?",
    "has-spiral-arms": "Is there any sign of spiral arms (yes or no)?",
    "bar": "Does a straight bar of light run through the centre (yes or no)?",
    "bulge-size": "How prominent is the bright central bulge compared with the rest of the galaxy?",
    "how-rounded": "How rounded is this smooth galaxy: completely round, in between, or cigar-shaped?",
    "edge-on-bulge": "Does this edge-on disk have a central bulge, and what shape is it?",
    "spiral-winding": "How tightly are the spiral arms wound?",
    "spiral-arm-count": "How many spiral arms are there?",
}


def instructions(question):
    answers = api.QUESTIONS[question]
    about = ABOUT.get(question, f"Galaxy Zoo question: '{question}'.")
    return ("You see a galaxy image from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: " + about
            + " Answer as the majority of volunteers would. Reply with exactly one of these words and nothing "
            "else: " + ", ".join(answers) + ".")


def read_probabilities(reply, options):
    table = reply if isinstance(reply, dict) else {}
    for key in ("probabilities", "probs"):
        if isinstance(table.get(key), dict):
            table = table[key]
    vals = []
    for option in options:
        v = table.get(option)
        vals.append(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None)
    if any(v is None for v in vals):
        return vals
    total = sum(vals)
    if total <= 0:
        return [None] * len(options)
    return [v / total for v in vals]


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo and len(asked) < MAX_CALLS:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            options = list(api.QUESTIONS[q])
            vals = read_probabilities(api.ask_probabilities(self.ask[q], image, options), options)
            found[q] = vals
            for a, v in zip(options, vals):
                if v is None or v >= GATE:
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked and f not in todo]
        return api.result(api.clip(api.values(found)))


def optimise(program):
    api.handover(program)
    try:
        pool = api.pool()
        random.Random(0).shuffle(pool)
        n_hold = min(40, max(4, len(pool) // 3))
        heldout = pool[:n_hold]
        trainset = pool[n_hold:n_hold + 60]
        short = api.time_left() < 600
        optimizer = dspy.MIPROv2(
            metric=api.metric,
            prompt_model=api.proposer_lm(),
            task_model=api.lm(),
            auto=None,
            num_candidates=2 if short else 5,
            max_bootstrapped_demos=0,
            max_labeled_demos=0,
            num_threads=8,
            verbose=False,
            track_stats=False,
        )
        settings = dict(
            trainset=trainset,
            valset=heldout,
            num_trials=2 if short else 10,
            minibatch=not short,
            minibatch_size=min(15, len(heldout)),
            minibatch_full_eval_steps=5,
            data_aware_proposer=False,
            program_aware_proposer=False,
            fewshot_aware_proposer=False,
            tip_aware_proposer=True,
        )
        try:
            best = optimizer.compile(program, requires_permission_to_run=False, **settings)
        except TypeError as err:
            if "requires_permission_to_run" not in str(err):
                raise
            best = optimizer.compile(program, **settings)
        api.handover(best)
        return best
    except Exception:
        return program
