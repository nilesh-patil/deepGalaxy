"""Prompt optimisation for the text route with ``dspy.GEPA``.

The program is one predictor, image in and free text out. A plain adapter sends a single user turn (image, then
instruction), the same request that training and scoring use, so GEPA changes the instruction text alone. Its examples
come from the train split. The validation subset is scored before and after the optimisation.

    python -m search.prompt_gepa --served-name qwen3.5-0.8b@base --api-base http://localhost:8000/v1 \
        --n-train 100 --n-dev 100 --max-metric-calls 1500 --out runs/x/d

``--out`` receives ``record.json``, ``prompt_seed.txt``, ``prompt_optimised.txt``, ``val_replies.jsonl`` and ``gepa/``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

import dspy
import numpy as np
from dspy.adapters.base import Prompt
from dspy.lm15 import Message, TextPart

from vlm import data
from vlm.checks import constant_checks
from vlm.prompts import SEED_PROMPT, parse_answer
from vlm.envinfo import environment
from vlm.score import score, scorer_fingerprint
from .reflect import proposer_setting

PROMPT_SPLIT_SEED = 7


class PlainImageAdapter(dspy.Adapter):
    """One user turn, the image and then the instructions. The whole reply is the answer."""

    def format(self, signature, demos, inputs) -> Prompt:
        parts = list(inputs["image"].format()) + [TextPart(signature.instructions)]
        return Prompt(messages=(Message.user(parts),), system=None)

    def parse(self, signature, completion):
        return {"answer": completion}


class GalaxyVotes(dspy.Signature):
    image: dspy.Image = dspy.InputField()
    answer: str = dspy.OutputField()


class GalaxyProgram(dspy.Module):
    """Uses the plain adapter for its own call. The optimiser's calls keep the default one."""

    def __init__(self, instructions: str = SEED_PROMPT):
        super().__init__()
        self.predict = dspy.Predict(GalaxyVotes.with_instructions(instructions))

    def forward(self, image):
        with dspy.context(adapter=PlainImageAdapter()):
            return self.predict(image=image)

    @property
    def prompt(self) -> str:
        return self.predict.signature.instructions


def examples(split: data.GalaxySplit) -> list[dspy.Example]:
    out = []
    for i, gid in enumerate(split.ids):
        out.append(dspy.Example(image=dspy.Image(split.image(i)), galaxy_id=gid,
                                target=split.targets[i].tolist(), votes=split.votes[i].tolist()).with_inputs("image"))
    return out


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """``1 - RMSE`` of one galaxy, with feedback on its three worst questions."""
    reply = getattr(pred, "answer", "") or ""
    p = parse_answer(reply)
    target, votes = np.array([gold.target], dtype=float), np.array([gold.votes])
    res = score(p[None, :], target, votes)
    lines = []
    worst = sorted(((v, q) for q, v in res["rmse_per_question"].items() if np.isfinite(v)), reverse=True)[:3]
    for v, q in worst:
        sl = data.QUESTION_SLICES[q]
        names = data.QUESTIONS[q]
        said = ", ".join(f"{a}={'?' if not np.isfinite(x) else round(100 * x)}" for a, x in zip(names, p[sl]))
        truth = ", ".join(f"{a}={round(100 * x)}" for a, x in zip(names, target[0][sl]))
        lines.append(f"{q}: answered [{said}], volunteers said [{truth}] (RMSE {v:.2f})")
    feedback = f"RMSE {res['rmse']:.3f} for this galaxy. Worst questions:\n" + "\n".join(lines)
    if res["n_missing"]:
        feedback += (f"\n{res['n_missing']} of 30 values could not be read from the reply; unreadable lines are "
                     "scored as a uniform guess. The reply must be ten lines 'question: answer=N ...' with "
                     "whole-number percentages.")
    return dspy.Prediction(score=1.0 - res["rmse"], feedback=feedback)


def score_on_val(program, lm, n: int, threads: int) -> dict:
    """Score, checks and replies on the first ``n`` galaxies of the validation subset."""
    val = data.GalaxySplit("val", n=n)
    exs = examples(val)
    replies = [None] * len(exs)

    def one(i):
        with dspy.context(lm=lm):
            replies[i] = program(image=exs[i].image).answer

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, range(len(exs))))
    pred = np.stack([parse_answer(r or "") for r in replies])
    return {"result": score(pred, val.targets, val.votes), "checks": constant_checks(pred, val.targets, val.votes),
            "replies": replies, "ids": val.ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--api-base", default="http://localhost:8000/v1")
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-dev", type=int, default=100)
    ap.add_argument("--max-metric-calls", type=int, default=1500)
    ap.add_argument("--val-n", type=int, default=500)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed-prompt-file")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from dspy.teleprompt.gepa.instruction_proposal import MultiModalInstructionProposer

    from .reflect import reflection_lm

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lm = dspy.LM(f"openai/{a.served_name}", model_type="chat", api_base=a.api_base, api_key="local", temperature=0.0,
                 max_tokens=256, cache=True)
    dspy.configure(lm=lm)

    pool = data.GalaxySplit("train", n=a.n_train + a.n_dev, seed=PROMPT_SPLIT_SEED)
    exs = examples(pool)
    trainset, devset = exs[: a.n_train], exs[a.n_train:]

    seed_prompt = Path(a.seed_prompt_file).read_text() if a.seed_prompt_file else SEED_PROMPT
    student = GalaxyProgram(seed_prompt)
    before = score_on_val(student, lm, a.val_n, a.threads)

    gepa = dspy.GEPA(
        metric=metric, max_metric_calls=a.max_metric_calls, reflection_lm=reflection_lm(),
        instruction_proposer=MultiModalInstructionProposer(), reflection_minibatch_size=4,
        candidate_selection_strategy="pareto", use_merge=False, num_threads=a.threads,
        track_stats=True, log_dir=str(out / "gepa"), seed=0,
    )
    optimised = gepa.compile(student, trainset=trainset, valset=devset or trainset)
    new_prompt = optimised.prompt
    after = score_on_val(optimised, lm, a.val_n, a.threads)

    (out / "prompt_seed.txt").write_text(seed_prompt)
    (out / "prompt_optimised.txt").write_text(new_prompt)
    stats = getattr(optimised, "detailed_results", None)
    tried = []
    if stats is not None:
        for i, cand in enumerate(stats.candidates):
            tried.append({"candidate": i, "dev_score": stats.val_aggregate_scores[i],
                          "parents": stats.parents[i] if hasattr(stats, "parents") else None,
                          "prompt": cand.prompt if hasattr(cand, "prompt") else str(cand)})
    record = {
        "served_name": a.served_name, "n_train": len(trainset), "n_dev": len(devset), "val_n": a.val_n,
        "max_metric_calls": a.max_metric_calls,
        "val_before": before["result"], "val_after": after["result"],
        "val_checks_before": before["checks"], "val_checks_after": after["checks"],
        "prompt_changed": new_prompt != seed_prompt, "candidates": tried,
        "versions": {name: importlib.metadata.version(name) for name in ("dspy", "gepa")},
        "proposer": os.environ.get("PROPOSER_NAME", "unnamed"),
        "proposer_setting": proposer_setting(images=True),
        "scorer": scorer_fingerprint(), "splits": data.splits_fingerprint(),
        "environment": environment(),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    with open(out / "val_replies.jsonl", "w") as fh:
        for gid, r0, r1 in zip(before["ids"], before["replies"], after["replies"]):
            fh.write(json.dumps({"id": gid, "reply_seed": r0, "reply_optimised": r1}) + "\n")
    print(json.dumps({"val_rmse_seed": before["result"]["rmse"], "val_rmse_optimised": after["result"]["rmse"],
                      "n_missing_seed": before["result"]["n_missing"], "n_missing_optimised": after["result"]["n_missing"],
                      "candidates": len(tried)}))


if __name__ == "__main__":
    main()
