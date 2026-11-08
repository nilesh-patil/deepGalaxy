"""The proposal step of the generation searches: one request text in, the proposer's reply out.

``batch_search`` and ``code_search`` do the rest in plain code. A job whose ``runs/<job>/proposal.txt`` says ``dspy``
sends the request through a ``dspy.Predict`` over the signature below, any other job calls the proposer command
directly. The request text and the command behind it are the same in both cases.
"""

from __future__ import annotations

import os
from pathlib import Path

from .reflect import run_proposer

REPO = Path(__file__).resolve().parent.parent
_proposers: dict[float, object] = {}


def through_dspy(job: str) -> bool:
    try:
        return (REPO / "runs" / job / "proposal.txt").read_text().split()[0] == "dspy"
    except (OSError, IndexError):
        return False


def _build(timeout: float):
    import dspy
    from dspy.adapters.base import Prompt
    from dspy.lm15 import Message, Response, TextPart, Usage

    class Propose(dspy.Signature):
        """Write the next candidates of a search from everything measured so far."""

        request: str = dspy.InputField(desc="objective, background, the best candidate, every result so far, the reply format")
        reply: str = dspy.OutputField(desc="the new candidates, in the format the request asks for")

    class RequestAdapter(dspy.Adapter):
        """The request text as one user turn, and the whole reply as the answer."""

        def format(self, signature, demos, inputs) -> Prompt:
            return Prompt(messages=(Message.user([TextPart(inputs["request"])]),), system=None)

        def parse(self, signature, completion):
            return {"reply": completion}

    class Engine:
        def complete(self, request):
            text = "\n".join(p.text for p in request.messages[-1].parts if isinstance(p, TextPart))
            reply = run_proposer(text, timeout=timeout)
            return Response(id=None, model=request.model, message=Message.assistant([TextPart(reply)]),
                            finish_reason="stop", usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))

    class Proposer(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predict = dspy.Predict(Propose)
            self.lm = dspy.BaseLM(model=f"command/{os.environ.get('PROPOSER_NAME', 'proposer')}", engine=Engine(),
                                  cache=False, num_retries=1)

        def forward(self, request: str):
            with dspy.context(lm=self.lm, adapter=RequestAdapter()):
                return self.predict(request=request)

    return Proposer()


def ask(job: str, request: str, timeout: float = 600) -> str:
    """The proposer's reply to ``request``."""
    if not through_dspy(job):
        return run_proposer(request, timeout=timeout)
    if timeout not in _proposers:
        _proposers[timeout] = _build(timeout)
    return _proposers[timeout](request=request).reply
