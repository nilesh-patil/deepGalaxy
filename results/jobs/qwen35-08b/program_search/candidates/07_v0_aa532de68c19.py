"""One short call per question walking the tree (at most three per galaxy), each reply a single answer word
read as normalised answer-token probabilities. The optimisation step gives every question's predictor
labelled examples: pool galaxies whose volunteers clearly agreed, with the majority answer word as the
assistant turn. dspy.LabeledFewShot draws them, with a few different draws. Each draw, and the zero-shot
program, is scored with api.metric on held-out pool galaxies, and the best is handed over. If a request with
example images is refused, the zero-shot program stays the candidate."""

import random

import dspy

from search import program_api as api

IDEA = "Answer-token probabilities per question (max 3 calls) with labelled image examples per question drawn by LabeledFewShot, kept only if they beat zero-shot on the pool."

GATE = 0.2
MAX_CALLS = 3
K_FIRST = 2
K_REST = 1
OUT = next(iter(api.GalaxyVotes.output_fields))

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
    return ("This is a galaxy image from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: " + about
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


class One(dspy.Module):
    def __init__(self, predictor):
        super().__init__()
        self.predict = predictor

    def forward(self, image):
        return self.predict(image=image)


def majority_examples(pool, question, per_answer=3):
    answers = list(api.QUESTIONS[question])
    where = api.question_slice(question)
    picked = {a: [] for a in answers}
    for ex in pool:
        fr = list(ex.fractions)[where]
        if not fr or any(v is None for v in fr):
            continue
        votes = ex.votes if isinstance(ex.votes, dict) else {}
        count = votes.get(question, 10)
        if isinstance(count, (int, float)) and count < 10:
            continue
        top = max(range(len(answers)), key=lambda i: fr[i])
        if fr[top] < 0.6 or len(picked[answers[top]]) >= per_answer:
            continue
        picked[answers[top]].append(ex.copy(**{OUT: answers[top]}))
    return [ex for a in answers for ex in picked[a]]


def with_demos(program, by_question, seed):
    cand = program.deepcopy()
    for q, pred in cand.ask.items():
        exs = list(by_question.get(q, []))
        if not exs:
            continue
        random.Random(seed).shuffle(exs)
        k = K_FIRST if q == api.FIRST_QUESTION else K_REST
        compiled = dspy.LabeledFewShot(k=k).compile(One(pred), trainset=exs, sample=True)
        pred.demos = list(compiled.predict.demos)
    return cand


def works(program, ex):
    try:
        vals = api.values_of(program(image=ex.image))
        return any(v is not None for v in vals)
    except Exception:
        return False


def number(result):
    return float(getattr(result, "score", result))


def optimise(program):
    api.handover(program)
    try:
        pool = api.pool()
        random.Random(0).shuffle(pool)
        n_hold = min(24, max(4, len(pool) // 3))
        heldout, source = pool[:n_hold], pool[n_hold:n_hold + 600]
        by_question = {q: majority_examples(source, q) for q in program.ask}
        evaluate = dspy.Evaluate(devset=heldout, metric=api.metric, num_threads=8, display_progress=False)
        best, best_score = program, number(evaluate(program))
        for seed in range(4):
            if api.time_left() < 300:
                break
            cand = with_demos(program, by_question, seed)
            if not works(cand, heldout[0]):
                break
            score = number(evaluate(cand))
            if score > best_score:
                best, best_score = cand, score
                api.handover(best)
        return best
    except Exception:
        return program
