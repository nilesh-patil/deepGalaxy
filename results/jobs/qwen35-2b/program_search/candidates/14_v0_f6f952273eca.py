"""Five calls per galaxy instead of one, all sent at once. Each call covers one branch of the question tree:
smooth or featured with how rounded; edge-on with bulge shape; bar with bulge size; spiral arms with winding and
arm count; anything odd. Each call gives the volunteers' own question wording and lists the answers. For a
follow-up question it says which parent answer led to it (taken from api.FOLLOW_UP) and asks for the percentages
among the volunteers who were asked it. These are the fractions that are scored, and a single ten-line call
leaves that easy to misread. Replies are read line by line with the standard parsers, divided per question by
their sum and clipped. A line that cannot be read stays without a value. No optimisation step: this measures the
grouped, conditional framing alone, at about 1500 short calls for the 300 galaxies."""

import concurrent.futures

import dspy

from search import program_api as api

IDEA = "Five parallel per-branch calls with real Galaxy Zoo wording and explicit conditional framing of follow-ups (percentages among those asked); zero-shot, no optimisation."

GROUPS = (
    ("smooth-or-featured", "how-rounded"),
    ("disk-edge-on", "bulge-shape"),
    ("bar", "bulge-size"),
    ("has-spiral-arms", "spiral-winding", "spiral-arm-count"),
    ("something-odd",),
)

WORDING = {
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk? (smooth = a featureless glow; featured-or-disk = any disk, arms, bar or structure; artifact = a star or a bad image, which is rare)",
    "how-rounded": "How rounded is the smooth galaxy? (completely round, in between, or cigar-shaped)",
    "disk-edge-on": "Could this be a disk viewed edge-on, as a thin streak or needle?",
    "bulge-shape": "Does the edge-on disk have a bulge at its centre, and if so what shape is it?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge, compared with the rest of the galaxy?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
    "something-odd": "Is there anything odd about the galaxy, such as a ring, a lens, a dust lane, a disturbance or a merger?",
}


def parents(question):
    return [(pq, pa) for (pq, pa), follow in api.FOLLOW_UP.items() if question in follow]


def condition(question):
    ps = parents(question)
    if not ps:
        return "Every volunteer was asked this question."
    led = " or ".join("'" + a + "' to '" + q + "'" for q, a in ps)
    return ("Only the volunteers who had answered " + led + " were asked this question; give the percentages "
            "among those volunteers, as if that earlier answer were true.")


def make_groups():
    out, seen = [], set()
    for g in GROUPS:
        g = tuple(q for q in g if q in api.QUESTIONS and q not in seen)
        if g:
            out.append(g)
            seen.update(g)
    for q in api.QUESTIONS:
        if q not in seen:
            out.append((q,))
            seen.add(q)
    return out


def instruction(group):
    parts = ["This is an image of a galaxy from the Sloan Digital Sky Survey. Many Galaxy Zoo volunteers looked at "
             "it and answered questions about its shape. They often disagreed, so the votes are usually split "
             "between the answers. For each question below, estimate what percentage of the volunteers who were "
             "asked it chose each answer."]
    for q in group:
        parts.append("- " + q + ": " + WORDING.get(q, "") + " The answers: " + ", ".join(api.QUESTIONS[q]) +
                     ". " + condition(q))
    parts.append("Answer with exactly these lines and nothing else, each N a whole number from 0 to 100, the "
                 "numbers on each line adding up to 100:")
    parts += [api.FORMAT_LINES[q] for q in group]
    return "\n".join(parts)


def read(text, question):
    try:
        vals = list(api.parse(text)[api.question_slice(question)])
    except Exception:
        vals = [api.NO_VALUE] * len(api.QUESTIONS[question])
    if all(v is None for v in vals):
        for line in text.splitlines():
            if question in line:
                try:
                    got = list(api.parse_question(line, question))
                except Exception:
                    continue
                if any(v is not None for v in got):
                    return got
    return vals


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.groups = make_groups()
        self.ask = {"g" + str(i): dspy.Predict(api.GalaxyVotes.with_instructions(instruction(g)))
                    for i, g in enumerate(self.groups)}

    def call(self, i, image):
        try:
            return api.ask(self.ask["g" + str(i)], image) or ""
        except Exception:
            return ""

    def forward(self, image):
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.groups)) as ex:
            texts = list(ex.map(lambda i: self.call(i, image), range(len(self.groups))))
        found = {}
        for group, text in zip(self.groups, texts):
            for q in group:
                found[q] = read(text, q)
        return api.result(api.clip(api.normalise(api.values(found))))
