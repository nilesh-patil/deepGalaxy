"""The proposer of the two file searches as a DSPy program, and the states it is optimised on.

The program is one ``dspy.Predict`` with the parts of a plain request (``search/code_search.py``) as inputs:

    background          the fixed text of the search: objective, rules for a file, harness interface
    candidate_table     every earlier candidate: id, tags, idea -> validation RMSE on the 300, or the failure
    files_shown         the files the plain search shows, each with its heading
    files_wanted        number of files the reply must hold
    candidates_left     number of candidates that can be tried after these

``render`` puts the request together, with the instruction text in the place of ``ASK``. With ``ASK`` itself as the
instructions it is the plain search's request byte for byte. ``search/proposer_gepa.py`` optimises only that text. The
language model is the proposer command with the time limit and retries of the plain search.

A state is what an earlier search showed its proposer before one of its generations, rebuilt from the candidate
records in ``results/jobs/<job>/``. The table in it holds validation numbers and no test numbers.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"   # read only
FIELDS = ("background", "candidate_table", "files_shown", "files_wanted", "candidates_left")
PLACEHOLDERS = ("{k}", "{left}", "{trial}", "{trial_val}")
ARM_OF = {"cnn-search": "ladder", "tf-search": "transformer"}
# files given in the first generations, in the order they ran
GIVEN = {"ladder": ["cnn/rungs/convnet.py", "cnn/rungs/densenet.py"],
         "transformer": ["transformer/rungs/patch_sigmoid.py", "transformer/rungs/patch_softmax.py"]}


def texts(arm: str) -> dict:
    from cnn import task as ladder

    from . import code_search

    if arm == "transformer":
        from transformer import task

        return {"objective": task.OBJECTIVE, "background": task.BACKGROUND, "ask": task.ASK, "group": "category"}
    return {"objective": ladder.OBJECTIVE, "background": ladder.BACKGROUND, "ask": code_search.ASK, "group": "family"}


def use_arm(arm: str):
    """Set the texts of ``code_search`` for the arm, as its ``main`` does."""
    from . import code_search as cs

    t = texts(arm)
    cs.ARM, cs.GROUP, cs.OBJECTIVE, cs.BACKGROUND, cs.ASK = arm, t["group"], t["objective"], t["background"], t["ask"]
    return cs


def state_inputs(k: int, rows: list[dict], out: Path, left: int, given: list[tuple[str, str]], arm: str) -> dict:
    """The inputs for one request, in the words of ``code_search.prompt_for``."""
    cs = use_arm(arm)
    t = texts(arm)
    group = t["group"]
    table = ("Every candidate so far (id, tags, idea -> result):\n" + "\n".join(cs.summary_line(r) for r in rows)) if rows else ""
    shown, blocks = set(), []
    done = [r for r in rows if r["state"] == "done"]
    if done:
        best = min(done, key=lambda r: r["val_rmse"])
        blocks.append(f"The best file so far, candidate {best['candidate']} (validation RMSE {best['val_rmse']:.4f}):\n```python\n"
                      + (out / best["source_file"]).read_text() + "```")
        shown.add(best["candidate"])
        families = {}
        for r in sorted(done, key=lambda r: r["val_rmse"]):
            families.setdefault(r.get(group), r)
        for fam, r in families.items():
            if r["candidate"] not in shown and len(shown) < 4:
                shown.add(r["candidate"])
                blocks.append(f"The best file of the {group} '{fam}', candidate {r['candidate']} (validation RMSE "
                              f"{r['val_rmse']:.4f}):\n```python\n" + (out / r["source_file"]).read_text() + "```")
    for name, text in given:
        blocks.append(f"A file that is trained in this same generation, as given (you do not have its result yet): {name}\n"
                      f"```python\n{text}```")
    return {"background": t["objective"] + "\n\n" + t["background"], "candidate_table": table,
            "files_shown": "\n\n".join(blocks), "files_wanted": int(k), "candidates_left": int(left)}


def fill(instructions: str, k: int, left: int) -> str:
    """Fill in the placeholders. If ``{k}`` or ``{left}`` was lost in optimisation, both numbers are added in a line."""
    from .code_search import TRIAL_SECONDS, TRIAL_VAL

    text = (instructions.replace("{k}", str(k)).replace("{left}", str(left))
            .replace("{trial}", str(TRIAL_SECONDS)).replace("{trial_val}", str(TRIAL_VAL)))
    if "{k}" not in instructions or "{left}" not in instructions:
        text = text.rstrip("\n") + f"\n\nFiles wanted in this reply: {k}. Candidates left after these: {left}.\n"
    return text


def render(instructions: str, inputs: dict) -> str:
    """The whole request, in the order of ``code_search.prompt_for``."""
    parts = [inputs["background"]]
    if inputs["candidate_table"]:
        parts.append(inputs["candidate_table"])
    if inputs["files_shown"]:
        parts.append(inputs["files_shown"])
    # DSPy drops the last newline of the instructions, ASK ends with one
    parts.append(fill(instructions.strip() + "\n", int(inputs["files_wanted"]), int(inputs["candidates_left"])))
    return "\n\n".join(parts)


# the states of an earlier search
def records(job: str) -> tuple[list[dict], Path]:
    """The candidate rows of an earlier search and a folder in which their ``source_file`` paths resolve."""
    src = RESULTS / "jobs" / job
    rows = [json.loads(line) for line in (src / "candidates.jsonl").read_text().splitlines() if line.strip()]
    folder = Path(tempfile.mkdtemp(prefix="states_"))
    os.symlink(src / "files", folder / "candidates", target_is_directory=True)
    return rows, folder


def states(job: str, rounds: int = 20) -> list[dict]:
    """One state per generation of a stored search."""
    arm = ARM_OF[job]
    rows, folder = records(job)
    out = []
    for g in sorted({r["generation"] for r in rows}):
        before = [r for r in rows if r["generation"] < g]
        here = [r for r in rows if r["generation"] == g]
        given_names = [r["given_file"] if r.get("given_file") else None for r in here]
        # the ladder search names its given files in the reason text only
        given_names = [n or (r["reason"][len("given file "):] if str(r.get("reason", "")).startswith("given file ") else None)
                       for n, r in zip(given_names, here)]
        given = [(n, (REPO / n).read_text()) for n in given_names if n]
        left = rounds - len(before) - len(here)
        out.append({"state": f"{job} generation {g}", "job": job, "arm": arm, "generation": g, "rows_before": len(before),
                    "given": [n for n, _ in given], "candidates_left": left,
                    "inputs": state_inputs(1, before, folder, left, given, arm)})
    return out


# the program
def program_classes():
    """Made on first use, so that the rest of the module works without DSPy."""
    import dspy
    from dspy.adapters.base import Prompt
    from dspy.lm15 import Message, TextPart

    class ProposerSignature(dspy.Signature):
        background: str = dspy.InputField(desc="the fixed text of the search: objective, rules of a file, harness interface")
        candidate_table: str = dspy.InputField(desc="every earlier candidate: id, tags, idea -> validation RMSE or failure")
        files_shown: str = dspy.InputField(desc="the files the search shows: best so far, best per family, given files")
        files_wanted: int = dspy.InputField(desc="how many files the reply must hold")
        candidates_left: int = dspy.InputField(desc="how many candidates can be tried after these")
        reply: str = dspy.OutputField(desc="for each file: '### Candidate <n>: <idea>', 'Based on: ...', the complete file")

    class ProposerAdapter(dspy.Adapter):
        """Sends the request as one user turn and takes the whole reply as the output."""

        def format(self, signature, demos, inputs) -> Prompt:
            return Prompt(messages=(Message.user([TextPart(render(signature.instructions, inputs))]),), system=None)

        def parse(self, signature, completion):
            return {"reply": completion}

    class ProposerProgram(dspy.Module):
        def __init__(self, instructions: str):
            super().__init__()
            self.propose = dspy.Predict(ProposerSignature.with_instructions(instructions))

        def forward(self, background, candidate_table, files_shown, files_wanted, candidates_left):
            with dspy.context(adapter=ProposerAdapter()):
                out = self.propose(background=background, candidate_table=candidate_table, files_shown=files_shown,
                                   files_wanted=files_wanted, candidates_left=candidates_left)
            # a metric call needs to know which instructions it scored
            return dspy.Prediction(reply=out.reply, instructions=self.instructions)

        @property
        def instructions(self) -> str:
            return self.propose.signature.instructions

    return ProposerSignature, ProposerAdapter, ProposerProgram


class PlainEngine:
    """The proposer command. A single user turn goes out as its bare text, as in the plain search."""

    def __init__(self, timeout: float = 2400, retries: int = 2):
        self.timeout, self.retries = timeout, retries

    def complete(self, request):
        from dspy.lm15 import Message, Response, TextPart, Usage

        from . import reflect

        msgs = list(request.messages)
        if request.system is None and len(msgs) == 1 and msgs[0].role == "user" and all(isinstance(p, TextPart) for p in msgs[0].parts):
            prompt = "\n".join(p.text for p in msgs[0].parts)
            reply = reflect.run_proposer(prompt, timeout=self.timeout, retries=self.retries)
            return Response(id=None, model=request.model, message=Message.assistant([TextPart(reply)]),
                            finish_reason="stop", usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))
        return reflect.CommandEngine().complete(request)


def program_lm(timeout: float = 2400, retries: int = 2):
    """Uncached, because every call is a new proposal."""
    import dspy

    name = os.environ.get("PROPOSER_NAME", "proposer")
    return dspy.BaseLM(model=f"command/{name}", engine=PlainEngine(timeout, retries), cache=False, num_retries=1)


def program(instructions: str):
    return program_classes()[2](instructions)


def ask(instructions: str, k: int, rows: list[dict], out: Path, left: int, given: list[tuple[str, str]], arm: str) -> str:
    """Request one generation with these instructions and return the reply."""
    import dspy

    inputs = state_inputs(k, rows, out, left, given, arm)
    with dspy.context(lm=program_lm()):
        return program(instructions)(**inputs).reply
