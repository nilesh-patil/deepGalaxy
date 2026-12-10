"""Two calls per galaxy, sent at once. The first is the stored prompt as written. The second first writes one
sentence describing what it sees, then the ten lines, with follow-ups framed among the volunteers asked. That
describe-then-answer version had the clearest per-galaxy signal so far. Each reply is read with the standard
parser and divided per question by its sum. The two are then averaged place by place (the plain mean of
repeated calls), divided per question by their sum again and clipped. A call that fails gives no values. It is
not filled. No optimisation step. The expected scoring time is about the two single-call times added together,
about 800 s."""

import concurrent.futures

import dspy

from search import program_api as api

IDEA = "Two-prompt ensemble: stored prompt + describe-then-answer prompt per galaxy, plain mean of the two normalised replies; zero-shot."


def look_instruction():
    base = api.stored_prompt() or api.SEED_INSTRUCTIONS
    lines = "\n".join(api.FORMAT_LINES[q] for q in api.QUESTIONS)
    return (base + "\n\nWork in two steps. First write one short sentence, at most 30 words, describing what you "
            "can see in this image: its overall shape, whether it looks like a smooth glow or shows a disk, spiral "
            "arms, a bar or a central bulge, anything unusual, and how clear the image is. Then, using what you "
            "described, write the ten answer lines, one per line, in exactly this format, each N a whole number "
            "from 0 to 100 and the numbers on each line adding up to 100:\n" + lines + "\nFor a follow-up "
            "question, give the percentages among the volunteers who were asked it, as if the earlier answer that "
            "leads to it were true. Volunteers often disagree, so the votes are usually split between the answers. "
            "Write nothing after the ten lines.")


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.plain = dspy.Predict(api.GalaxyVotes.with_instructions(api.stored_prompt() or api.SEED_INSTRUCTIONS))
        self.look = dspy.Predict(api.GalaxyVotes.with_instructions(look_instruction()))

    def call(self, which, image):
        predictor = self.plain if which == 0 else self.look
        try:
            return api.ask(predictor, image) or ""
        except Exception:
            return ""

    def forward(self, image):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            texts = list(ex.map(lambda w: self.call(w, image), (0, 1)))
        parsed = [api.normalise(api.parse(t)) for t in texts]
        return api.result(api.clip(api.normalise(api.mean(parsed))))
