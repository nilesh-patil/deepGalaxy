"""One short call per answer of each question the tree reaches: 'what share of the volunteers chose X?', answered
with one digit, the share in tens of percent (0 = under 10 percent, 5 = about 50 percent, 9 = 90 percent or more).
The value is the expected value over the model's probabilities of the ten digit tokens, turned from tens of
percent into a fraction. The two questions with more than three answers (bulge size, arm count) are read in one
call each, as the probabilities of the answers' number tokens. Each question's values are divided by their sum
and clipped. The tree is walked level by level, with the calls of a level in parallel. A follow-up is asked only
where its parent answer is the largest of its question or holds at least 45 percent. This keeps the call count
near 12 per galaxy, where the earlier all-30-answers version ran out of time. No optimisation step."""

import concurrent.futures

import dspy

from search import program_api as api

IDEA = "Digit-share expected value per answer (graded, soft fractions), tree walked with only plausible branches followed, ~12 short calls per galaxy; no optimisation."

DIGITS = [str(d) for d in range(10)]
MAX_PER_ANSWER = 3
FOLLOW_AT = 0.45

HINTS = {
    "smooth-or-featured": "Smooth means a featureless, rounded or elliptical glow; featured-or-disk means any visible disk, spiral arms, bar or other structure; artifact means a star, a satellite trail or a bad image, which is rare.",
    "disk-edge-on": "Yes if the disk is seen side-on, as a thin streak or needle.",
    "has-spiral-arms": "Yes if any spiral arm pattern is visible, even a faint one.",
    "bar": "Yes if a straight elongated bar crosses the centre of the galaxy.",
    "bulge-size": "How large and bright the central bulge is compared with the disk.",
    "something-odd": "Yes for rings, lenses, tidal tails, mergers, dust lanes or irregular shapes.",
    "how-rounded": "Completely round, in between, or elongated like a cigar.",
    "bulge-shape": "The shape of the central bulge of a disk seen edge-on.",
    "spiral-winding": "How tightly the spiral arms wrap around the centre.",
    "spiral-arm-count": "How many distinct spiral arms are visible.",
}


def share_instruction(question, answer):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked the "
            f"question '{question}'. {HINTS.get(question, '')} The possible answers were: {answers}. Many "
            "volunteers looked at this image and they often disagreed, so most answers get some share of the votes. "
            f"Estimate what share of the volunteers chose the answer '{answer}'. Reply with a single digit only: the "
            "share in tens of percent, where 0 means under 10 percent, 1 means about 10 percent, 3 means about 30 "
            "percent, 5 means about 50 percent, 7 means about 70 percent and 9 means 90 percent or more.")


def choice_instruction(question):
    lines = [str(i + 1) + ") " + a for i, a in enumerate(api.QUESTIONS[question])]
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked the "
            f"question '{question}'. {HINTS.get(question, '')}\nThe possible answers were:\n" + "\n".join(lines) +
            "\nMany volunteers looked at this image and they often disagreed. Imagine one of them picked at random. "
            "Which answer did that volunteer give? Reply with the number of the answer only.")


def name_of(question, answer):
    return question + "__" + (answer if answer is not None else "all")


def flat(probs):
    if isinstance(probs, dict):
        for name in ("probabilities", "probs"):
            inner = probs.get(name)
            if isinstance(inner, dict):
                return inner
        return probs
    return {}


def prob_of(probs, token):
    total, seen = 0.0, False
    for key, p in probs.items():
        if isinstance(key, str) and isinstance(p, (int, float)) and not isinstance(p, bool):
            if key.strip().lower() == token.lower():
                total += float(p)
                seen = True
    return total if seen else None


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {}
        for q, answers in api.QUESTIONS.items():
            if len(answers) <= MAX_PER_ANSWER:
                for a in answers:
                    self.ask[name_of(q, a)] = dspy.Predict(api.GalaxyVotes.with_instructions(share_instruction(q, a)))
            else:
                self.ask[name_of(q, None)] = dspy.Predict(api.GalaxyVotes.with_instructions(choice_instruction(q)))

    def read_share(self, question, answer, image):
        probs = flat(api.ask_probabilities(self.ask[name_of(question, answer)], image, DIGITS, max_tokens=2))
        total, ev = 0.0, 0.0
        for d, tok in enumerate(DIGITS):
            p = prob_of(probs, tok)
            if p is not None and p > 0:
                total += p
                ev += p * d
        if total <= 0:
            return api.NO_VALUE
        return (ev / total) * 10.0 / 100.0   # tens of percent -> percent -> fraction

    def read_choice(self, question, image):
        labels = [str(i + 1) for i in range(len(api.QUESTIONS[question]))]
        probs = flat(api.ask_probabilities(self.ask[name_of(question, None)], image, labels, max_tokens=2))
        ps = [prob_of(probs, t) for t in labels]
        total = sum(p for p in ps if p is not None)
        if total <= 0:
            return [api.NO_VALUE] * len(labels)
        return [api.NO_VALUE if p is None else p / total for p in ps]

    def read(self, job, image):
        q, a = job
        if a is None:
            return self.read_choice(q, image)
        return self.read_share(q, a, image)

    def forward(self, image):
        found, asked, level = {}, set(), [api.FIRST_QUESTION]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            while level:
                asked.update(level)
                jobs = []
                for q in level:
                    if len(api.QUESTIONS[q]) <= MAX_PER_ANSWER:
                        jobs += [(q, a) for a in api.QUESTIONS[q]]
                    else:
                        jobs.append((q, None))
                got = list(ex.map(lambda j: self.read(j, image), jobs))
                by_job = dict(zip(jobs, got))
                nxt = []
                for q in level:
                    if len(api.QUESTIONS[q]) <= MAX_PER_ANSWER:
                        vals = [by_job[(q, a)] for a in api.QUESTIONS[q]]
                    else:
                        vals = by_job[(q, None)]
                    found[q] = vals
                    present = [v for v in vals if v is not None]
                    s = sum(present)
                    top = max(present) if present else None
                    for a, v in zip(api.QUESTIONS[q], vals):
                        go = v is None or s <= 0 or v / s >= FOLLOW_AT or v == top
                        if go:
                            for f in api.FOLLOW_UP.get((q, a), ()):
                                if f not in asked and f not in nxt:
                                    nxt.append(f)
                level = nxt
        return api.result(api.clip(api.normalise(api.values(found))))
