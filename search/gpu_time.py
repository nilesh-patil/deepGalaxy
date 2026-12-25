"""GPU time per job, written to ``results/jobs/<job>/gpu_time.json`` by ``search/export.py``.

Read from the working files under ``runs/``: ``gpu_ledger.json`` (VM starts and stops) and the queue logs of the later
runs (``runs/p3``). The output has hours per VM and seconds per queue step, without times of day, dates or VM names.
``search/approaches.py`` reads it.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from . import job_folders

RUNS = Path(__file__).resolve().parent.parent / "runs"
VM_HOURS = ("hours the VMs created under this job's name were running, from each start to each stop, all stages of the "
            "job together (set-up, prompt optimisation, search runs, the two-hour run, scoring, waiting); VMs were handed "
            "from job to job, so this is not the time of this job alone")
STEP_TIME = ("wall clock of the run's training step and of its scoring step in the queue of the VM it ran on, from the start "
             "of each step to its end (model build, compilation, the readings and the copies included)")


LOST_CONTACT = 600   # use the VM's own timing if the log's is longer by more than this many seconds


def clock(text: str) -> int:
    h, m, sec = (int(x) for x in text.split(":"))
    return 3600 * h + 60 * m + sec


def queue_steps(folder: Path) -> list[dict]:
    """Steps from the queue log of one VM: name, elapsed seconds, exit status, and the job and run it trained or
    scored."""
    what = {}
    for path in sorted(folder.glob("queue*.txt*")):
        for line in path.read_text().splitlines():
            parts = [x.strip() for x in line.split("|")]
            if len(parts) < 4:
                continue
            name, command, folders = parts[0], parts[3], parts[4] if len(parts) > 4 else ""
            scored = re.search(r"--stored runs/([\w.-]+)/([\w.-]+)", command)
            trained = re.search(r"--out runs/([\w.-]+)/([\w.-]+)", command) or (command == "WAIT" and re.match(r"runs/([\w.-]+)/([\w.-]+)", folders))
            if scored and "--test" in command:
                what[name] = ("scoring", scored.group(1), scored.group(2))
            elif trained and not scored:
                what[name] = ("training", trained.group(1), trained.group(2))
    log = folder / "driver_log.txt"
    steps, started, day, before = [], {}, 0, 0
    for line in log.read_text().splitlines() if log.exists() else []:
        m = re.match(r"(\d\d:\d\d:\d\d) (\S+?):? (started|over, rc (\d+))", line)
        if not m:
            continue
        t = clock(m.group(1)) + day
        if t < before:   # past midnight
            day, t = day + 86400, t + 86400
        before, name = t, m.group(2)
        if m.group(3) == "started":
            started.setdefault(name, []).append(t)
        elif started.get(name):
            kind, job, run = what.get(name, ("shared", None, None))
            steps.append({"step": name, "seconds": t - started[name][-1], "rc": int(m.group(4)), "kind": kind, "job": job, "run": run,
                          "starts": len(started[name])})
    # If the driver loses contact with the VM during a step, the log shows the end of the step only once contact is
    # back. The VM times each step itself, so its figure is used when the log's is much longer.
    on_vm = {}
    timed = folder / "vm" / "runs" / "p3" / "steps.txt"
    for line in timed.read_text().splitlines() if timed.exists() else []:
        m = re.fullmatch(r"(\S+) rc=(\d+) seconds=(\d+)", line.strip())
        if m:
            on_vm[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    for s in steps:
        rc, seconds = on_vm.get(s["step"], (None, None))
        if rc == 0 and s["rc"] == 0 and s["seconds"] - seconds > LOST_CONTACT:
            s.update(seconds=seconds, timed_on_vm=True)
    return steps


def write(jobs: list[str]) -> None:
    """Write ``gpu_time.json`` for each job: the hours of its own VMs, all stages together, and the seconds of the
    training and scoring step of each later run."""
    from .export import LATER_STAGES, RESULTS, slot, write_json

    ledger = RUNS / "gpu_ledger.json"
    runs_of: dict[str, list] = {}
    for entry in (json.loads(ledger.read_text()).values() if ledger.exists() else []):
        runs_of.setdefault(entry["vm"], []).append(entry)
    later: dict[tuple, dict] = {}
    for n, folder in enumerate(sorted(p for p in (RUNS / "p3").glob("*") if (p / "driver_log.txt").exists()), start=1):
        steps = queue_steps(folder)
        shared = sum(s["seconds"] for s in steps if s["kind"] == "shared" or s["job"] == "p3")
        trained = len({(s["job"], s["run"]) for s in steps if s["kind"] == "training" and s["job"] != "p3"})
        for s in steps:
            stage = next((k for k, v in LATER_STAGES.items() if v[1] == s["run"]), None)
            if s["kind"] == "shared" or s["job"] == "p3" or stage is None:
                continue
            entry = later.setdefault((s["job"], stage), {"vm": f"later-run VM {n}", "what": STEP_TIME})
            if s["rc"] == 0 or f"{s['kind']}_seconds" not in entry:
                entry.update({f"{s['kind']}_step": s["step"], f"{s['kind']}_seconds": s["seconds"], f"{s['kind']}_rc": s["rc"],
                              f"{s['kind']}_starts": s["starts"]})
                if s.get("timed_on_vm"):
                    entry[f"{s['kind']}_seconds_note"] = ("the VM's own timing of the step: the machine driving it lost contact "
                                                         "with the VM while the step ran")
            entry["not_included"] = (f"set-up of the VM, cache builds, speed checks and trial runs: {shared} seconds on that VM, "
                                     f"shared by the {trained} runs trained there")
    texts = {p.parent.name: p.read_text() + ((p.parent / "candidates.jsonl").read_text() if (p.parent / "candidates.jsonl").exists() else "")
             for p in job_folders.glob(RESULTS, "*/job.json")}
    for job in jobs:
        out = RESULTS / "jobs" / job
        if not (out / "job.json").exists():
            continue
        vms, running = [], False
        for name in sorted(runs_of):
            place = slot(name, job)
            if place == "first" or re.fullmatch(r"w\d+", place):
                stops = [e for e in runs_of[name] if e.get("stop")]
                running |= len(stops) < len(runs_of[name])
                hours = sum((datetime.fromisoformat(e["stop"]) - datetime.fromisoformat(e["start"])).total_seconds() for e in stops) / 3600
                vms.append({"vm": place, "starts": len(runs_of[name]), "hours": round(hours, 3)})
        record = {"vm_hours": None, "later_runs": {stage: v for (j, stage), v in sorted(later.items()) if j == job}}
        if vms and not running:
            record["vm_hours"] = {
                "what": VM_HOURS, "vms": vms, "total_hours": round(sum(v["hours"] for v in vms), 3),
                "also_ran_on_vms_of": sorted(set(re.findall(r"reused-from-([a-z0-9.-]+?)(?=[\"\s,;:)]|$)", texts.get(job, ""))) - {job}),
                "its_vms_also_ran": sorted(other for other, text in texts.items() if other != job and f"reused-from-{job}" in
                                           re.findall(r"reused-from-[a-z0-9.-]+?(?=[\"\s,;:)]|$)", text))}
        write_json(out / "gpu_time.json", record)
