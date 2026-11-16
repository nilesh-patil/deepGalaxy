"""An example candidate (shown to the proposer as an illustration of the interface): one call per question,
walking the question tree, with examples chosen by bootstrapped few-shot on the program pool."""

import dspy

from search import program_api as api

IDEA = "One call per question, asked only where the tree reaches it; two bootstrapped examples per question from the pool."


def instructions(question):
    answers = ", ".join(api.QUESTIONS[question])
    return ("This is an image of a galaxy from the Sloan Digital Sky Survey. Galaxy Zoo volunteers were asked: "
            f"'{question}' with the answers {answers}. Estimate what percentage of volunteers chose each answer. "
            "Answer with exactly one line in this format, each N a whole number from 0 to 100, the numbers adding "
            "up to 100:\n" + api.FORMAT_LINES[question])


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = {q: dspy.Predict(api.GalaxyVotes.with_instructions(instructions(q))) for q in api.QUESTIONS}

    def forward(self, image):
        found, todo, asked = {}, [api.FIRST_QUESTION], set()
        while todo:
            q = todo.pop(0)
            if q in asked:
                continue
            asked.add(q)
            vals = api.parse_question(api.ask(self.ask[q], image), q)
            found[q] = vals
            for a, v in zip(api.QUESTIONS[q], vals):
                if v is None or v > 0:   # follow every answer the reply did not rule out
                    todo += [f for f in api.FOLLOW_UP[(q, a)] if f not in asked]
        return api.result(api.values(found))


def optimise(program):
    trainset = api.pool()[:40]
    best = dspy.BootstrapFewShot(metric=api.metric, metric_threshold=0.7, max_bootstrapped_demos=2,
                                 max_labeled_demos=0, max_rounds=1).compile(program, trainset=trainset)
    api.handover(best)
    return best
