"""Elapsed time of the prompt stages of each model job, written to ``results/jobs/<job>/stage_time.json``.

    python -m search.stage_time                 every model job with a record in results/jobs
    python -m search.stage_time qwen35-2b       one job

``search/export.py`` calls it too, and ``search/cost_plan.py`` reads the result. The input is the logs and records under
``runs/``. The output has seconds and counts, without times of day, dates or host names:

* ``prompt_optimisation``: every attempt of stage d (base model) and stage b (trained text adapter). Seconds from the
  first to the last time-stamped line of the optimiser's log, metric calls, iterations, and the number and seconds of
  the proposer's replies, during which the GPU is held. The validation scoring before and after is not included.
* ``text_route_reading``: the validation pass of the search run that stage b used.
* ``adapter_of_stage_b``: whether the adapter of that run is still on this machine and complete.
"""

from __future__ import annotations

import json
import re
import struct
import sys
from datetime import datetime
from pathlib import Path

from . import job_folders

RUNS = Path(__file__).resolve().parent.parent / "runs"
STAMP = re.compile(r"(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d) INFO")
PROGRESS = re.compile(r"(\d+)/(\d+) \[")
WHAT = ("elapsed seconds of the prompt stages of this job, from the raw logs and run records of the job; see "
        "search/stage_time.py for what each number spans")
SPAN = ("seconds from the first to the last time-stamped line of the optimiser's log: the optimisation loop with its "
        "metric calls on the served model and the proposer's replies; the 300-galaxy validation scoring before and "
        "after it and the start of the model server are not inside")


def optimiser_log(path: Path, own: bool) -> dict:
    text = path.read_text(errors="replace")
    stamps = [datetime.strptime(s, "%Y/%m/%d %H:%M:%S") for s in STAMP.findall(text)]
    progress = PROGRESS.findall(text)
    iterations = [int(x) for x in re.findall(r"Iteration (\d+):", text)]
    replies = []
    proposer = path.parent / "proposer_log.jsonl"
    if proposer.exists():
        replies = [json.loads(line) for line in proposer.read_text().splitlines() if line.strip()]
    return {"log": f"{path.parent.name}/log.txt in " + ("the job's folder" if own else
                                                        "the folder of the second VM the stage ran on (stages_from in the job's export notes)"),
            "finished": '"val_rmse_optimised"' in text,
            "seconds_first_to_last_log_line": int((stamps[-1] - stamps[0]).total_seconds()) if len(stamps) > 1 else None,
            "metric_calls_reached": int(progress[-1][0]) if progress else None,
            "metric_calls_budget": int(progress[-1][1]) if progress else None,
            "iterations": max(iterations) if iterations else None,
            "proposer_replies": len(replies),
            "proposer_reply_seconds": round(sum(float(r.get("seconds") or 0) for r in replies), 1)}


def run_record(job: str, folders: list[str], run: int) -> Path | None:
    name = f"round_{run:02d}"
    for folder in folders:
        for p in sorted((RUNS / folder).glob(f"vm*/{folder}/f/{name}/record.json")) + [RUNS / folder / "f" / name / "record.json"]:
            if p.exists():
                return p
    return None


def adapter_state(path: Path) -> dict:
    """Size of a safetensors file and whether its length agrees with its header. No weights are loaded."""
    out = {"file": str(path.relative_to(RUNS.parent)), "on_this_machine": path.exists()}
    if not path.exists():
        return out
    size = path.stat().st_size
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
    out.update(bytes=size, tensors=sum(1 for k in header if k != "__metadata__"), complete=(8 + n + end == size))
    return out


def job_record(job: str, info: dict, notes: dict) -> dict:
    folders = [job] + ([notes["stages_from"]] if notes.get("stages_from") else [])
    record = {"what": WHAT, "prompt_optimisation": {"span": SPAN}, "text_route_reading": None, "adapter_of_stage_b": None}
    for stage in ("d", "b", "b_premature"):
        attempts = [optimiser_log(RUNS / f / stage / "log.txt", f == job) for f in folders if (RUNS / f / stage / "log.txt").exists()]
        if attempts:
            record["prompt_optimisation"][stage] = attempts
    run = (info.get("numbers") or {}).get("b_text_round")
    if run is None:
        record["no_stage_b"] = (info.get("numbers") or {}).get("b_note") or "no stage b in the records"
        return record
    found = run_record(job, folders, int(run))
    if found:
        r = json.loads(found.read_text())
        p = r.get("val_predict") or {}
        record["text_route_reading"] = {
            "run": int(run), "record": str(found.relative_to(RUNS.parent)), "n": r.get("val_n"),
            "seconds": p.get("seconds"), "images_per_second": p.get("images_per_second"), "batch_size": p.get("batch_size"),
            "new_tokens_per_image": p.get("new_tokens_per_image"), "prompt_tokens": p.get("prompt_tokens"),
            "train_seconds": r.get("train_seconds"), "load_seconds": r.get("load_seconds")}
        record["adapter_of_stage_b"] = {"run": int(run), **adapter_state(found.parent / "adapter" / "adapter_model.safetensors")}
    else:
        record["adapter_of_stage_b"] = {"run": int(run), "on_this_machine": False, "file": None}
    return record


def write(jobs: list[str]) -> None:
    from .export import RESULTS, hand_notes, write_json

    for job in jobs:
        out = RESULTS / "jobs" / job
        if not (out / "job.json").exists():
            continue
        info = json.loads((out / "job.json").read_text())
        if info.get("kind") != "model job":
            continue
        write_json(out / "stage_time.json", job_record(job, info, hand_notes(job)))


def main() -> int:
    from .export import RESULTS

    jobs = sys.argv[1:] or sorted(p.parent.name for p in job_folders.glob(RESULTS, "*/job.json"))
    write(jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
