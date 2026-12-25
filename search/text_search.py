"""Variant B of ``results/protocol_dspy_autoresearch.md``: search the fine-tuning config of the text route together with
the program that uses the trained model, for one model.

A candidate is a variant A program with two additions, ``CONFIG`` and ``target_reply`` (``search/text_check.py``).
Loop, pool and repairs come from ``search/program_search.py``. For each candidate, on a VM of the search
(``galaxy-tb-<job>*``):

1. trial of the program on 20 galaxies with the model as shipped
2. recording: the program runs over training galaxies, ``target_reply`` stands in for the model, and every request with
   its reply is a training pair (``search/program_run.py --record-only``)
3. 20 minutes of training on the pairs (``vlm/train_requests.py``)
4. scoring with the new adapter on the first 300 validation galaxies, in at most 20 minutes

The first candidate is given: variant A's winner with ``--given-a``, else the single call of stage ``d``. Its config is
the one behind stage ``b``.

After the search, each as its own command:

    --two-hour   train the winner for 2 hours and keep the best of 2 to 8 readings on the second 300 (ids 301-600 of
                 vlm/splits/val_ids.txt)
    --gepa       run GEPA once on the kept adapter, use its program if the RMSE on the second 300 is not higher
    --final      score on the validation pool and the test data. Needs final_check.json, written after reading the
                 final by hand. Refuses a full test expected to take over 25 GPU-hours unless accepted for the job

    python -m search.text_search --job lfm25-vl-450m                            the search
    python -m search.text_search --job lfm25-vl-450m --synthetic --out /tmp/x   stand-ins for model and VMs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import program_search as ps
from .program_run import RECORD, RECORD_TWO_HOUR, candidate_hash, model_of
from .program_search import REPO, Search, read_rows, winner_of
from .reflect import run_proposer
from .text_check import CONFIG_KEYS, check_text_source, config_of

LIMITS = dict(trial_seconds=240, trial_n=20, train_seconds=1200, score_seconds=1200, val_n=300)
TWO_HOUR_SECONDS = 7200
GEPA = dict(calls=600, train=100, val=100)
FINAL_GUARD_GPU_HOURS = 25.0
ADAPTER_PORT = 8001
SECOND = "val_second"

TARGET_STAGE_D = '''

# --- added for variant B (by hand, before the search; nothing above this line changed) ---------------------------
# The config of the text-route round the model's stage b adapter came from (fields of variant B only).
CONFIG = {config}


def target_reply(request_text, fractions):
    """The reply the single call expects: the ten-line format of the stored prompt, each answer a whole
    percentage; a question nobody was asked is left out (as in the examples of the program pool)."""
    lines = []
    for question, answers in api.QUESTIONS.items():
        values = fractions[api.question_slice(question)]
        if any(v is None for v in values):
            continue
        lines.append(question + ": " + " ".join(a + "=" + str(int(round(min(1.0, max(0.0, v)) * 100)))
                                                 for a, v in zip(answers, values)))
    return "\\n".join(lines)
'''

OBJECTIVE = """\
Find the pair (fine-tuning config of the text route, DSPy program) that gets the most out of one small
vision-language model trained for 20 minutes on one L4 GPU to answer the way the program asks, at predicting
Galaxy Zoo 2 vote fractions from galaxy images: write candidate files whose predictions reach the lowest RMSE on
300 validation galaxies. Lower is better."""

B_PART = """\
VARIANT B: WHAT IS DIFFERENT FROM THE PROGRAM SEARCH DESCRIBED ABOVE
The model is trained before the program is scored. A candidate file is a program as described above (same
interface, same rules, same source check) that also holds:

1. CONFIG = {{...}}: a literal dict, the fine-tuning config of the text route (a LoRA adapter trained with
   cross-entropy on the reply text). Fields (any left out take the default shown): {config_doc}
   There is no regression head: every value comes from the model's generated text or the probabilities of its
   answer tokens.
2. def target_reply(request_text, fractions): the reply the program expects to one of its requests about a
   galaxy whose 30 vote fractions are known (`fractions`, in the order of api.ANSWERS). For a question nobody
   was asked for that galaxy the rule is handed no fraction (None for each of its answers) and decides what it
   writes then; its docstring must say what it writes, that case included. `request_text` is the text of the request's last user turn (instructions and input fields,
   as the model sees them). It must be a fixed function of these two and of nothing else: the question tree of
   api (its constants and api.question_slice) and plain Python only; no model, pool, clock, randomness or state
   kept between calls; it is called twice on the same arguments and must give the same text. For a request
   that reads answer-token probabilities, the target is the answer token the model should write.

How a candidate is trained: the program is run over training galaxies (the validation pool excluded) with a
stand-in for the model that answers every request with target_reply(...) for that galaxy; every request and its
target reply is one training pair. The adapter is trained on those pairs for {train} s of training clock (model
loading not counted) with the candidate's CONFIG. The galaxy's own image is augmented as CONFIG says.
Then the program as written is scored with the trained adapter on the 300 in at most {score} s.
There is NO optimisation step during this search: a file must not define optimise(); its instructions and
examples are as written in the file (examples may be chosen from api.pool() in __init__ by a fixed rule, e.g.
the first k, but nothing is fitted). After the search the winner is trained for 2 hours and one GEPA run
rewrites its instructions; neither is part of the candidate.
The trial runs the program on {trial_n} program-pool galaxies against the untrained model, then records its
training pairs; a file that fails either can be repaired at most twice.
Training memory: one L4 has 24 GB; batch_size x (requests' length) must fit; grad_checkpoint trades speed for
memory. A request with several images (examples before the question) is longer to train and to answer."""

ASK_B = """\
This is generation {g} of {generations}. Write exactly {k} new candidate files (program + CONFIG +
target_reply). They train and run at the same time and none of them sees the others' results, so spend them on
{k} different directions (how the model is asked and trained to answer, how many calls, which config), not on
small variations of one idea. {left} more candidates can be tried after these.

Reply with {k} sections and nothing else, each of the form

### Candidate <n>: <one line: what this file tries and why>
Based on: <the id of the candidate above whose file you started from, or "new">
```python
<the complete file>
```
"""


def config_doc() -> str:
    from vlm import config as vconfig

    parts = []
    for key in CONFIG_KEYS:
        rng = vconfig.RANGES.get(key) or vconfig.CHOICES.get(key)
        parts.append(f"{key} (default {vconfig.DEFAULTS[key]!r}" + (f", {rng}" if rng else "") + ")")
    return "; ".join(parts) + "; image_size: null or 64..1024; processor_kwargs: a mapping for the image processor."


def stage_b_config(job: str) -> tuple[dict, str]:
    """The config behind the model's stage b (variant B's fields) and a note on where it comes from."""
    numbers = json.loads((REPO / "results" / "jobs" / job / "job.json").read_text()).get("numbers", {})
    rnd = numbers.get("b_text_round")
    if rnd is None:   # qwen35-9b
        return {}, "the default text-route config (the model has no stage b)"
    rows = [json.loads(line) for line in (REPO / "results" / "jobs" / job / "candidates.jsonl").read_text().splitlines()]
    cfg = next(r["config"] for r in rows if r.get("round") == rnd)
    return {k: cfg[k] for k in CONFIG_KEYS if k in cfg}, f"the config of round {rnd} of the config search (stage b's round)"


def given_file(job: str, out: Path, given_a: str | None) -> tuple[Path, dict]:
    """The given first candidate and a description of it, written once and reused."""
    path = out / "given.py"
    info_path = out / "given.json"
    if path.exists() and info_path.exists():
        return path, json.loads(info_path.read_text())
    cfg, cfg_from = stage_b_config(job)
    if given_a:   # candidate_b.py is that winner with target replies added by hand
        src = Path(given_a) if Path(given_a).is_absolute() else REPO / given_a
        text = (src / "candidate_b.py").read_text()
        state = src / "program.json"
        info = {"program": "the winning program of variant A, as saved", "from": str(src.relative_to(REPO)),
                "state": str(state.relative_to(REPO)), "config": cfg, "config_from": cfg_from}
    else:
        text = (REPO / ps.GIVEN_FILE).read_text() + TARGET_STAGE_D.format(config=json.dumps(cfg, sort_keys=True))
        info = {"program": "the single call of the earlier DSPy prompt stage (stage d)", "from": ps.GIVEN_FILE,
                "state": None, "config": cfg, "config_from": cfg_from}
    path.write_text(text)
    info_path.write_text(json.dumps(info, indent=1))
    return path, info


B_HOLD = REPO / "runs" / "phase3" / "b_hold"   # while it exists, no generation and no 2-hour run starts
B_HOLD_FULL_TEST = REPO / "runs" / "phase3" / "b_hold_full_test"   # job names, one per line: stop before the full test
B_SKIP_SAME = REPO / "runs" / "phase3" / "b_skip_same_other"   # same as --skip-same-other
# lines "<job> <GPU-hours>": accept a full-test pass over the guard, up to that figure
B_ACCEPT_FULL_TEST = REPO / "runs" / "phase3" / "b_accept_full_test"


def plan_over_the_guard(expected: dict, job: str) -> dict:
    """The plan with the job's acceptance noted in it. Raises SystemExit unless that many hours were accepted."""
    ceiling = accepted_ceiling(job)
    hours = expected["expected_full_test_gpu_hours"]
    if ceiling is None or hours > ceiling:
        raise SystemExit(f"refused: {hours} GPU-hours expected for the full-test pass, more than "
                         f"{FINAL_GUARD_GPU_HOURS}"
                         + (f" and more than the {ceiling} accepted for this job" if ceiling is not None else ""))
    return dict(expected, accepted_over_the_guard={"job": job, "up_to_gpu_hours": ceiling})


def accepted_ceiling(job: str) -> float | None:
    """GPU-hours accepted for this job's full test in ``b_accept_full_test``, or None."""
    if not B_ACCEPT_FULL_TEST.exists():
        return None
    for line in B_ACCEPT_FULL_TEST.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == job:
            try:
                return float(parts[1])
            except ValueError:
                return None
    return None


def status_file() -> Path:
    return Path(os.environ.get("GALAXY_STATUS_FILE") or Path.home() / "projects" / "galaxy-status.txt")


def launch_gate(status_file: Path = None, hold: Path = None) -> list[str]:
    """Reasons not to start a new generation: the ``b_hold`` file, or an automatic question in the status file (the
    projected GPU-hours are over the limit)."""
    status_file, hold = status_file or globals()["status_file"](), hold or B_HOLD
    reasons = []
    try:
        n = sum("QUESTION (automatic)" in line for line in status_file.read_text(errors="replace").splitlines())
    except OSError:
        n = 0
    if n:
        reasons.append(f"{n} automatic question(s) in the status file")
    if hold.exists():
        reasons.append("the variant B hold marker is set")
    return reasons


B_FINALS_ALL = REPO / "runs" / "phase3" / "b_finals_all"   # lifts the limit of the next line
FINALS_BEFORE_CHECKPOINT = 5   # so many models may start their 2-hour run without that file
FINALS_WAIT_SECONDS = 300


def finals_started(runs: Path = None) -> list[str]:
    return sorted(p.parents[2].name for p in (runs or REPO / "runs").glob("*/text_search/two_hour/started.json"))


def finals_gate(job: str, runs: Path = None, finals_all: Path = None, status: Path = None, hold: Path = None) -> list[str]:
    """Reasons not to start ``job``'s 2-hour run: those of ``launch_gate``, or the limit on new jobs without
    ``b_finals_all``."""
    reasons = launch_gate(status, hold)
    started = finals_started(runs)
    if job not in started and len(started) >= FINALS_BEFORE_CHECKPOINT and not (finals_all or B_FINALS_ALL).exists():
        reasons.append(f"{len(started)} finals started ({', '.join(started)}) and the cost checkpoint is not passed "
                       "(no runs/phase3/b_finals_all)")
    return reasons


def wait_for_finals_gate(job: str, out: Path, runs: Path = None, finals_all: Path = None, wait: float = None) -> None:
    """Wait until ``finals_gate`` is open and mark the run as started. Locked, so concurrent starts count each other."""
    import fcntl

    runs = runs or REPO / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    last = None
    while True:
        with open(runs / ".b_finals.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            reasons = finals_gate(job, runs, finals_all)
            if not reasons:
                mark = out / "two_hour" / "started.json"
                if not mark.exists():
                    mark.parent.mkdir(parents=True, exist_ok=True)
                    mark.write_text(json.dumps({"job": job, "finals_started_before": finals_started(runs)}) + "\n")
                return
        if reasons != last:
            with open(out / "held.jsonl", "a") as fh:
                fh.write(json.dumps({"before": "the 2-hour run", "reasons": reasons}) + "\n")
            print("2-hour run waiting: " + "; ".join(reasons), flush=True)
            last = reasons
        time.sleep(FINALS_WAIT_SECONDS if wait is None else wait)


def pool_vm_hours(pool_job: str, since: float | None = None, names: set | None = None) -> float:
    """VM-hours of the pool from the cloud's operation history, up to now for a VM still up. ``since`` (unix time) skips
    earlier operations, ``names`` collects the VMs created."""
    from datetime import datetime

    proc = subprocess.run(["gcloud", "compute", "operations", "list", f"--filter=targetLink~galaxy-{pool_job}",
                           "--format=json(operationType,targetLink,endTime,status,error)"],
                          capture_output=True, text=True, timeout=600)
    # a lapsed sign-in or an empty answer must not be recorded as 0 hours
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"VM-hours of galaxy-{pool_job} not read: the cloud did not answer (gcloud exit "
                           f"{proc.returncode}): {proc.stderr.strip()[-300:]}")
    out = proc.stdout
    name = re.compile(r"galaxy-" + re.escape(pool_job) + r"(-w\d+|-p\d+)?")   # -p<n>: a VM for one part of a pass
    ops = sorted((o for o in json.loads(out) if o.get("status") == "DONE" and not o.get("error")
                  and "/instances/" in o["targetLink"] and name.fullmatch(o["targetLink"].rsplit("/", 1)[1])),
                 key=lambda o: o["endTime"])
    if not ops:   # the pool has had VMs, so an empty list is a failed query
        raise RuntimeError(f"VM-hours of galaxy-{pool_job} not read: the cloud listed no operation of its VMs")
    stamp = lambda t: datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()   # noqa: E731
    up, total = {}, 0.0
    for o in ops:
        vm, kind, t = o["targetLink"].rsplit("/", 1)[1], o["operationType"], stamp(o["endTime"])
        if since is not None and t < since:
            continue
        if kind in ("insert", "start"):
            up.setdefault(vm, t)
        elif kind in ("stop", "delete", "compute.instances.guestTerminate", "compute.instances.preempted",
                      "compute.instances.hostError", "suspend") and vm in up:
            total += t - up.pop(vm)
    now = time.time()
    hours = round((total + sum(now - t for t in up.values())) / 3600, 3)
    if names is not None:
        names.update(o["targetLink"].rsplit("/", 1)[1] for o in ops if o["operationType"] == "insert"
                     and (since is None or stamp(o["endTime"]) >= since))
    return hours


def final_cost(out: Path, job: str) -> dict:
    """Measured cost of a model's final: the seconds in its records, and its VMs' uptime since the 2-hour run began."""
    rd = lambda rel: json.loads((out / rel).read_text()) if (out / rel).exists() else {}   # noqa: E731
    plan, two, train = rd("two_hour/plan.json"), rd("two_hour/result.json"), rd("two_hour/train/record.json")
    grec, gres, fin = rd("gepa/record.json"), rd("gepa/result.json"), rd("final/result.json")
    calls = [json.loads(line) for line in (out / "gepa" / "gate" / "calls.jsonl").read_text().splitlines()] \
        if (out / "gepa" / "gate" / "calls.jsonl").exists() else []
    gpu = lambda sec: round(sec / 3600, 3) if sec is not None else None   # noqa: E731   one L4 per VM
    rec_s = (plan.get("recording") or {}).get("seconds")
    steps = [{"step": "recording (2-hour run)", "seconds": rec_s, "gpu_hours": gpu(rec_s)},
             {"step": "training (2-hour run)", "seconds": train.get("train_seconds"), "gpu_hours": gpu(train.get("train_seconds"))}]
    for r in two.get("readings_scored", []):
        steps.append({"step": f"reading {r['reading']} (second 300)", "seconds": r.get("seconds_score"),
                      "gpu_hours": gpu(r.get("seconds_score"))})
    gsec = grec.get("seconds") or {}
    steps.append({"step": "GEPA (optimise and score after)", "seconds": round(sum(v or 0 for v in gsec.values()), 1),
                  "gpu_hours": gpu(sum(v or 0 for v in gsec.values())),
                  "metric_calls_limit": gres.get("metric_calls_limit"), "model_calls": grec.get("model_calls"),
                  "reflection_calls": sum(c.get("event") == "call" for c in calls),
                  "reflection_calls_refused": sum(c.get("event") == "refused" for c in calls)})
    if gres.get("before_used") == "scored again on the same galaxies":
        again = rd("gepa/before_same_galaxies/record.json")
        sec = (again.get("seconds") or {}).get("score")
        steps.append({"step": "GEPA: program before scored again on the same galaxies", "seconds": sec, "gpu_hours": gpu(sec)})
    for key, r in (fin.get("runs") or {}).items():
        steps.append({"step": f"final scoring {key}", "seconds": r.get("seconds_score"), "gpu_hours": gpu(r.get("seconds_score")),
                      "n": r.get("n"), "parts": r.get("parts")})
    mark = out / "two_hour" / "started.json"
    since = mark.stat().st_mtime if mark.exists() else None
    names: set = set()
    hours = pool_vm_hours(f"tb-{job}", since=since, names=names) if since is not None else None
    return {"job": job, "steps": steps,
            "gpu_hours_of_steps": round(sum(s_["gpu_hours"] or 0 for s_ in steps), 3),
            "vm_uptime_gpu_hours": hours, "vms": len(names),
            "basis": "steps: their own measured seconds (one L4 each); VM uptime: every VM of the job's final steps "
                     "from the cloud's operation history after the 2-hour run's start mark (set-up, model loads, "
                     "copies and idle time included)"}


def instructions_of(path: Path) -> dict | None:
    """The instruction of every predictor in a saved DSPy program."""
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    return {k: v["signature"].get("instructions") for k, v in state.items()
            if isinstance(v, dict) and isinstance(v.get("signature"), dict)}


def readings_for(seconds_per_galaxy: float) -> int:
    """The largest number of readings from 2 to 8 whose scoring (300 galaxies each) fits in one GPU-hour, else 2."""
    return max([r for r in range(2, 9) if r * 300 * seconds_per_galaxy <= 3600], default=2)


# machines
def ids_of(rec: dict | None) -> dict:
    """Number and hash of the galaxies a run scored, from ``ids_read.val`` in its record."""
    ids = ((rec or {}).get("ids_read") or {}).get("val") or {}
    return {"n": ids.get("distinct_ids"), "ids_sha256": ids.get("sha256_of_sorted_ids")}


def kept_reading_ids(two_hour_dir: Path, two: dict) -> dict:
    """The same for the kept reading, from the 2-hour result or else from the reading's own record."""
    kept = next((r for r in two.get("readings_scored", []) if r.get("reading") == two.get("kept_reading")), {})
    if kept.get("ids_sha256"):
        return {"n": kept.get("n"), "ids_sha256": kept["ids_sha256"]}
    path = two_hour_dir / f"reading_{two.get('kept_reading', 0):02d}" / "record.json"
    return ids_of(json.loads(path.read_text())) if path.exists() else {"n": None, "ids_sha256": None}


class TextVM(ps.VM):
    """Candidate code runs in the locked ``search`` environment, training and the endpoint in the one of stage b."""

    def __init__(self, job, pool_job, model, name, log):
        super().__init__(job, pool_job, model, name, log)
        self.adapter_base = f"http://127.0.0.1:{ADAPTER_PORT}/v1"

    def _setup_command(self) -> str:
        from . import remote

        if remote.uses_pixi(self.job):
            return remote.setup_command(self.job, "vlm search")
        return ("cd ~ && bash galaxy/cloud/setup_vm.sh > ~/setup.log 2>&1 && "
                "bash galaxy/cloud/setup_pixi.sh search >> ~/setup.log 2>&1")

    def _serve_cmd(self, served: str, port: int, adapter_rel: str | None = None) -> str:
        from vlm.models import MODELS

        from . import remote

        max_batch = 8 if MODELS[self.model].params_b >= 3 else 16
        extra = f" --adapter {adapter_rel}/adapter --config {adapter_rel}/config.yaml" if adapter_rel else ""
        return remote.python(self.job, f"-m vlm.serve --model {self.model} --name '{served}' --port {port} "
                                       f"--max-batch {max_batch}{extra}")

    def _up(self, port: int) -> bool:
        up = self.ssh(f"curl -s -o /dev/null -w '%{{http_code}}' http://127.0.0.1:{port}/v1/models")
        return b"200" in up.stdout

    def start_serving(self, served: str, port: int, adapter_rel: str | None, log_rel: str) -> float:
        # raises if the server exits while loading or stays silent for ps.SERVE_DEADLINE_SECONDS
        from vlm.models import MODELS

        t0 = time.time()
        ps.check_model_cache(self, MODELS[self.model].repo)   # an empty file in a clone's cache
        pid_rel = f"{log_rel}.pid"
        self.ssh(ps.serve_launch(self._serve_cmd(served, port, adapter_rel), log_rel, pid_rel))
        ps.wait_for_server(self, port, log_rel, pid_rel)
        return round(time.time() - t0, 1)

    def stop_serving(self, port: int) -> None:
        self.ssh(f"pkill -f -- 'vlm[.]serve .*--port {port}( |$)'; for i in $(seq 60); do "
                 f"curl -s -o /dev/null http://127.0.0.1:{port}/v1/models || break; sleep 2; done; sleep 3")

    def prepare(self) -> None:
        with self._lock:
            if self._ready:
                return
            times, t0 = {}, time.time()
            proc = subprocess.run([str(REPO / "cloud" / "push.sh"), self.name], capture_output=True, timeout=1800)
            if proc.returncode != 0:
                raise ConnectionError(f"could not send the code to galaxy-{self.name}")
            times["push_seconds"] = round(time.time() - t0, 1)
            t0 = time.time()
            ps.run_setup(self, self._setup_command())
            times["setup_seconds"] = round(time.time() - t0, 1)
            for rel in (f"results/jobs/{self.job}/job.json", f"results/jobs/{self.job}/prompts/d.txt"):
                if (REPO / rel).exists():
                    self.put(rel, (REPO / rel).read_bytes())
            self._ready = True
            self._log(event="prepared", worker=f"galaxy-{self.name}", **times)

    def ensure_base(self) -> None:
        self.prepare()
        if not self._up(ps.VM_ENDPOINT_PORT):
            self.stop_serving(ADAPTER_PORT)   # one model on the GPU at a time
            seconds = self.start_serving(self.served, ps.VM_ENDPOINT_PORT, None, f"runs/{self.pool_job}/serve_base.log")
            self._log(event="base endpoint started", worker=f"galaxy-{self.name}", model_load_seconds=seconds)

    def train(self, rel: str, pairs_rel: str, train_seconds: float, readings: int, timeout: float) -> None:
        from . import remote

        cmd = ("cd ~/galaxy || exit 9; (while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) > /dev/null 2>&1 & "
               f"BEAT=$!; mkdir -p {rel}; timeout -k 30 {int(timeout)} "
               + remote.python(self.job, f"-m vlm.train_requests --pairs {pairs_rel} --config {rel}/train_config.yaml "
                                         f"--out {rel} --train-seconds {train_seconds} --readings {readings}")
               + f" > {rel}/log_train.txt 2>&1; RC=$?; kill $BEAT; echo TRAIN-RC=$RC")
        proc = self.ssh(cmd, timeout=timeout + 600)
        if b"TRAIN-RC=" not in proc.stdout:
            raise ConnectionError(f"no answer from galaxy-{self.name} while training")

    def adapter_sha256(self, rel: str) -> dict:
        proc = self.ssh(f"cd ~/galaxy/{shlex.quote(rel)} && find adapter -type f -exec sha256sum {{}} + | sort -k2")
        return {line.split()[1]: line.split()[0] for line in proc.stdout.decode().splitlines() if line.strip()}

    def copy_adapter(self, rel: str, dest: Path) -> dict:
        """Copy the adapter to this machine and compare its sha256 sums with the VM's."""
        sums = self.adapter_sha256(rel)
        dest.mkdir(parents=True, exist_ok=True)
        remote_tar = subprocess.Popen([str(REPO / "cloud" / "ssh.sh"), self.name, f"cd ~/galaxy/{rel} && tar cf - adapter"],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        subprocess.run(["tar", "xf", "-", "-C", str(dest)], stdin=remote_tar.stdout, check=True)
        remote_tar.wait()
        local = {str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted((dest / "adapter").rglob("*")) if p.is_file()}
        if local != sums or not sums:
            raise RuntimeError("the copied adapter differs from the one on the VM")
        (dest / "adapter_sha256.json").write_text(json.dumps(sums, indent=1))
        return sums

    def delete_folder(self, rel: str) -> None:
        self.ssh(f"rm -rf ~/galaxy/{shlex.quote(rel)}")

    def put_adapter(self, local: Path, rel: str) -> None:
        names = [n for n in ("adapter", "config.yaml") if (local / n).exists()]
        tar = subprocess.Popen(["tar", "cf", "-", "-C", str(local)] + names, stdout=subprocess.PIPE)
        proc = subprocess.run([str(REPO / "cloud" / "ssh.sh"), self.name,
                               f"rm -rf ~/galaxy/{rel} && mkdir -p ~/galaxy/{rel} && tar xf - -C ~/galaxy/{rel}"],
                              stdin=tar.stdout, capture_output=True, timeout=3600)
        tar.wait()
        if proc.returncode != 0:
            raise ConnectionError(f"could not put the adapter on galaxy-{self.name}")


class TextStandIn(ps.StandIn):
    """The machine of ``--synthetic``: training writes a dummy adapter, a second fake endpoint serves it."""

    def __init__(self, name, root, endpoint, data, unparsed_share):
        super().__init__(name, root, endpoint)
        self.data, self.unparsed_share = data, unparsed_share
        self._adapter = None
        self.adapter_base = None
        self.trained: list[dict] = []

    def ensure_base(self):
        pass

    def prepare(self):
        pass

    def start_serving(self, served, port, adapter_rel, log_rel) -> float:
        from .program_synthetic import FakeEndpoint

        self._adapter = FakeEndpoint(self.data, self.unparsed_share, True, name=served)
        self.adapter_base = self._adapter.url
        return 0.0

    def stop_serving(self, port):
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None

    def train(self, rel, pairs_rel, train_seconds, readings, timeout):
        folder, pairs = self.root / rel, self.root / pairs_rel
        rows = [json.loads(line) for line in pairs.read_text().splitlines() if line.strip()]
        made = []
        for k in range(1, readings + 1):
            (folder / f"reading_{k:02d}" / "adapter").mkdir(parents=True, exist_ok=True)
            (folder / f"reading_{k:02d}" / "adapter" / "adapter_model.bin").write_bytes(f"stand-in {k}".encode())
            shutil.copyfile(folder / "train_config.yaml", folder / f"reading_{k:02d}" / "config.yaml")
            made.append({"reading": k, "seconds": train_seconds * k / readings, "steps": 10 * k})
        (folder / "adapter").mkdir(parents=True, exist_ok=True)
        (folder / "adapter" / "adapter_model.bin").write_bytes(b"stand-in")
        shutil.copyfile(folder / "train_config.yaml", folder / "config.yaml")
        rec = {"pairs": len(rows), "galaxies": len({r["id"] for r in rows}), "steps": 10, "train_seconds": train_seconds,
               "load_seconds": 0.0, "readings": made, "synthetic": True}
        (folder / "record.json").write_text(json.dumps(rec))
        self.trained.append({"rel": rel, "pairs": len(rows)})

    def adapter_sha256(self, rel):
        folder = self.root / rel / "adapter"
        return {str(p.relative_to(folder.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(folder.rglob("*")) if p.is_file()}

    def copy_adapter(self, rel, dest):
        sums = self.adapter_sha256(rel)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(self.root / rel / "adapter", dest / "adapter")
        (dest / "adapter_sha256.json").write_text(json.dumps(sums, indent=1))
        return sums

    def delete_folder(self, rel):
        shutil.rmtree(self.root / rel, ignore_errors=True)

    def put_adapter(self, local, rel):
        shutil.rmtree(self.root / rel, ignore_errors=True)
        for n in ("adapter", "config.yaml"):
            if (Path(local) / n).is_dir():
                shutil.copytree(Path(local) / n, self.root / rel / n)
            elif (Path(local) / n).exists():
                (self.root / rel).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(local) / n, self.root / rel / n)


class TextSyntheticWorkers(ps.SyntheticWorkers):
    def __init__(self, n, root, sizes, unparsed_share):
        from .program_synthetic import FakeEndpoint, SyntheticData

        data = SyntheticData(**sizes)
        self.machines = {f"synthetic-{i + 1}": TextStandIn(f"synthetic-{i + 1}", Path(root) / f"synthetic-{i + 1}",
                                                           FakeEndpoint(data, unparsed_share, True), data, unparsed_share)
                         for i in range(n)}


class TextVMWorkers(ps.VMWorkers):
    """The pool galaxy-tb-<job> (and -w2 .. -w4). It exchanges no VMs with other jobs."""

    def __init__(self, job, model, size, max_hours, out, first_zone=0, pool_job=None):
        from . import remote

        self.job, self.model, self.max_hours, self.out = job, model, max_hours, out
        self.pool_job = pool_job or f"tb-{job}"
        remote.mark_pixi(self.pool_job, like=job)
        self.pool = ps._program_pool_class()(self.pool_job, size, max_hours)
        self.machines = {}
        self.lock = threading.Lock()
        self.first_zone = first_zone
        self.first_lock = threading.Lock()
        threading.Thread(target=self.ensure_first, daemon=True).start()
        self.idle = ps.IdleRule(self.pool, self.pool_job, log=self.log)
        self.stop_sweeps = threading.Event()
        threading.Thread(target=self._sweeps, daemon=True).start()

    def delete_all(self) -> None:
        """Delete all VMs of the pool and its snapshot."""
        self.stop_sweeps.set()
        names = list(self.pool.members())
        if names:
            self.pool.delete(names)
            for n in names:
                self.log(event="deleted when the search stopped", worker=f"galaxy-{n}")
        subprocess.run([str(REPO / "cloud" / "clone.sh"), "forget", self.pool_job], capture_output=True)

    def machine(self, worker):
        with self.lock:
            if worker not in self.machines:
                self.machines[worker] = TextVM(self.job, self.pool_job, self.model, worker, self.log)
            return self.machines[worker]


# the search
class TextSearch(Search):
    uses_gate = False   # candidates have no optimisation step and need no proposer

    def __init__(self, a):
        self.a = a
        self.out = (Path(a.out) if Path(a.out).is_absolute() else REPO / a.out) if a.out else \
            REPO / "runs" / a.job / "text_search"
        (self.out / "candidates").mkdir(parents=True, exist_ok=True)
        self.path = self.out / "candidates.jsonl"
        self.pool_job = a.job if a.synthetic else f"tb-{a.job}"
        self.rel = f"runs/{self.pool_job}/text_search"
        if a.synthetic:
            from .program_synthetic import SYNTHETIC_PROMPT

            self.model = "synthetic"
            self.sizes = {"n_pool": a.synthetic_pool, "n_val": 620, "n_train": 60}
            self.workers = TextSyntheticWorkers(a.workers, self.out / "machines", self.sizes, a.unparsed_share)
            self.stored_prompt = SYNTHETIC_PROMPT.encode()
        else:
            self.model = model_of(a.job)
            self.sizes = None
            self.workers = TextVMWorkers(a.job, self.model, a.workers, a.max_hours, self.out, a.first_zone,
                                         f"tb-{a.vm_job}" if getattr(a, "vm_job", None) else None)
            self.stored_prompt = None
        self.limits = dict(trial_seconds=a.trial_seconds, trial_n=a.trial_n, optimise_seconds=0,
                           score_seconds=a.score_seconds, val_n=a.val_n, train_seconds=a.train_seconds,
                           record_n=a.record_n, record_seconds=a.record_seconds)
        self._gate = None
        self._gate_lock = threading.Lock()
        if not a.synthetic or a.given:
            given, self.given_info = given_file(a.job, self.out, a.given_a) if not a.synthetic else \
                self._synthetic_given()
            a.given = str(given.relative_to(REPO)) if given.is_relative_to(REPO) else str(given)
        self.setup_reopen("B")

    def _synthetic_given(self):
        path = self.out / "given.py"
        path.write_text((REPO / ps.GIVEN_FILE).read_text() + TARGET_STAGE_D.format(config='{"batch_size": 2}'))
        info = {"program": "the single call of stage d (synthetic)", "config": {"batch_size": 2}, "state": None}
        (self.out / "given.json").write_text(json.dumps(info))
        return path, info

    # hooks of the variant A loop
    def check(self, text: str, given: bool) -> list[str]:
        return check_text_source(text, proposal=not given)

    stopped_by_gate = False

    def may_start_generation(self, generation: int, rows: list[dict]) -> bool:
        """False while ``launch_gate`` gives a reason to wait, which is logged in ``held.jsonl``."""
        if self.a.synthetic and not os.environ.get("GALAXY_STATUS_FILE"):
            return True
        reasons = launch_gate()
        if reasons:
            with open(self.out / "held.jsonl", "a") as fh:
                fh.write(json.dumps({"before_generation": generation, "rounds_done": len(rows), "reasons": reasons}) + "\n")
            print(f"held before generation {generation}: " + "; ".join(reasons), flush=True)
            return False
        return True

    def after_generation(self, generation: int, info: dict) -> None:
        """Write the measured cost of the first generation for the cost plan."""
        if generation != 1:
            return
        hours = None if self.a.synthetic else pool_vm_hours(self.pool_job, since=self.a.pool_since)
        cost = {"job": self.a.job, "candidates": info["candidates"], "pool_vm_hours": hours,
                "gpu_hours_per_candidate": round(hours / info["candidates"], 3) if hours and info["candidates"] else None,
                "seconds": {"generation": info["seconds"], "proposer": info["proposer_seconds"]},
                "workers": info["workers"],
                "basis": "VM uptime of the pool from its first VM's creation to the end of generation 1 (set-up, model "
                         "loads, proposer turn and idle time included), divided by the generation's candidates"}
        (self.out / "first_generation_cost.json").write_text(json.dumps(cost, indent=1) + "\n")

    def trial_extra(self, base: str) -> list[str]:
        state = self.given_state() if base.startswith("given:") else None
        return ["--no-optimise"] + (["--state", f"{self.rel}/given_program.json"] if state else [])

    def given_state(self) -> Path | None:
        st = getattr(self, "given_info", {}).get("state")
        return REPO / st if st else None

    def program_run(self, worker, text, folder, step, token=None, extra=()):
        machine = self.workers.machine(worker)
        if step == "trial":
            machine.ensure_base()
        state = self.given_state()
        if state is not None and "--state" in extra:
            machine.put(f"{self.rel}/given_program.json", state.read_bytes())
        return super().program_run(worker, text, folder, step, token, extra)

    def after_trial(self, worker, text, folder, token, row, round_no, tokens, base):
        machine = self.workers.machine(worker)
        rel = f"{self.rel}/{folder.relative_to(self.out).as_posix()}"
        extra = self.trial_extra(base)
        rec = self.program_run(worker, text, folder, "record", None,
                               extra + ["--record-n", str(self.limits["record_n"]),
                                        "--record-seconds", str(self.limits["record_seconds"])])
        row["recording"] = rec.get("record")
        if rec.get("state") != "recorded":
            return rec
        _, cfg, _ = config_of(__import__("ast").parse(text))
        from .text_check import full_config

        whole = full_config(cfg or {}, self.model if not self.a.synthetic else "qwen3.5-0.8b")
        import yaml

        machine.put(f"{rel}/train/train_config.yaml", yaml.safe_dump(whole, sort_keys=False).encode())
        row["config"] = whole
        try:
            machine.stop_serving(ps.VM_ENDPOINT_PORT)   # free the GPU for training
            machine.train(f"{rel}/train", f"{rel}/record/pairs.jsonl", self.limits["train_seconds"], 0,
                          self.limits["train_seconds"] + 3600)
            got = machine.read(f"{rel}/train", ("record.json", "log_train.txt"))
        except ConnectionError as exc:
            return {"state": "failed", "failure": "endpoint", "error": str(exc)}
        (folder / "train").mkdir(parents=True, exist_ok=True)
        for name, data in got.items():
            (folder / "train" / name).write_bytes(data)
        if "record.json" not in got:
            log = got.get("log_train.txt", b"").decode(errors="replace")
            kind = "out of GPU memory in training" if "out of memory" in log.lower() else "crashed in training"
            return {"state": "failed", "failure": kind, "error": log[-3000:]}
        train = json.loads(got["record.json"])
        row["training"] = {k: train.get(k) for k in ("pairs", "galaxies", "steps", "requests_seen", "train_seconds",
                                                     "load_seconds", "first_loss", "last_loss", "peak_gpu_gb_reserved")}
        served = f"{self.model}@tb-{candidate_hash(text)}-r{round_no}"
        try:
            row["adapter_load_seconds"] = machine.start_serving(served, ADAPTER_PORT, f"{rel}/train", f"{rel}/serve_adapter.log")
            rec = self.program_run(worker, text, folder, "score_b", None,
                                   extra + ["--api-base", machine.adapter_base, "--served-name", served])
        finally:
            machine.stop_serving(ADAPTER_PORT)
        rec.setdefault("seconds", {})
        if isinstance(rec.get("seconds"), dict):
            rec["seconds"]["train"] = train.get("train_seconds")
        return rec

    def repair(self, text: str, error: str, what: str) -> str | None:
        request = (self.background() + "\n\n" + ps.REPAIR.format(what=what, error=ps.for_proposer(error[-2500:]), source=ps.for_proposer(text)))
        fixed = re.findall(r"```(?:python|py)?\n(.*?)\n```", run_proposer(request, timeout=1200, retries=2), flags=re.S)
        return max(fixed, key=len).rstrip() + "\n" if fixed else None

    def background(self) -> str:
        stdlib = ", ".join(sorted(__import__("search.program_check", fromlist=["STDLIB"]).STDLIB))
        given_text = (REPO / self.a.given).read_text() if self.a.given else ""
        a_part = ps.BACKGROUND.format(
            model=self.model, trial=int(self.limits["trial_seconds"]), trial_n=self.limits["trial_n"], optimise=0,
            score=int(self.limits["score_seconds"]), stdlib=stdlib, interface=ps.interface_text(), given=self.a.given,
            given_text=given_text, example=ps.EXAMPLE_FILE, example_text=(REPO / ps.EXAMPLE_FILE).read_text())
        b_part = B_PART.format(config_doc=config_doc(), train=int(self.limits["train_seconds"]),
                               score=int(self.limits["score_seconds"]), trial_n=self.limits["trial_n"])
        return a_part + "\n\n" + b_part

    def propose(self, k, rows, gen_dir, generation, given):
        cands, tried = [], {r.get("candidate") for r in rows}
        for attempt in range(2):
            need = k - len(cands)
            if need <= 0:
                break
            left = self.a.rounds - len(rows) - (len(given) + k)
            parts = [OBJECTIVE, self.background()]
            if rows:
                parts.append("Every candidate so far, with its file:\n\n" + "\n\n".join(self.summary_b(r) for r in rows))
            for name in given:
                parts.append(f"A file that runs in this same generation, as given (you do not have its result yet): {name}")
            parts.append(ASK_B.format(g=generation, generations=self.a.rounds // self.a.generation_size, k=need,
                                      left=max(0, left)))
            request = "\n\n".join(parts)
            (gen_dir / f"request_{attempt + 1}.txt").write_text(request)
            reply = run_proposer(request, timeout=2400, retries=2)
            (gen_dir / f"reply_{attempt + 1}.txt").write_text(reply)
            for text, reason, base in ps.parse_reply(reply):
                if candidate_hash(text) not in tried and len(cands) < k:
                    tried.add(candidate_hash(text))
                    cands.append((text, reason, base))
        if len(cands) < k:
            ps.fill_from_saved_replies(cands, k, tried, gen_dir)
        return cands + [None] * (k - len(cands))

    def summary_b(self, r: dict) -> str:
        block = ps.summary_block(r, self.out)
        t = r.get("training") or {}
        if t:
            block = block.replace("\n-> ", f"\n-> trained {t.get('train_seconds')} s on {t.get('pairs')} pairs "
                                           f"({t.get('steps')} steps, last loss {t.get('last_loss')}); ", 1)
        return block

    def finish(self, rows, write_winner=True):
        summary = super().finish(rows, write_winner)
        summary.update(variant="B", given=getattr(self, "given_info", None),
                       environment="synthetic" if self.a.synthetic else
                       "candidate code: locked pixi search environment; training and the endpoint: the environment "
                       "of the model's stage b (runs/<job>/environment.txt)")
        winner = winner_of(rows)
        if winner is not None and winner.get("config"):
            (self.out / "winner" / "config.yaml").write_text(__import__("yaml").safe_dump(winner["config"], sort_keys=False))
        (self.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        return summary

    GIVEN_AGAIN = "information only, outside the 20, not eligible to win (the given candidate run once more after its first run left no record)"

    def given_again(self) -> dict:
        """Run the given candidate once more, for information. It goes to ``given_again/`` and cannot win."""
        out = self.out / "given_again"
        out.mkdir(exist_ok=True)
        text = (REPO / self.a.given).read_text()
        base = f"given:{self.a.given}"
        row = {"information": self.GIVEN_AGAIN, "candidate": candidate_hash(text), "given_file": self.a.given,
               "val_n": self.limits["val_n"]}
        start = time.time()
        worker = self.workers.take(1)[0]
        row["worker"] = "a VM of its own (not of the search's pool), deleted after"
        problems = self.check(text, True)
        if problems:
            row.update(state="failed", failure="source check", error="; ".join(problems))
        else:
            trial = self.program_run(worker, text, out / "trial", "trial", None, self.trial_extra(base))
            row["trial"] = trial.get("trial")
            if trial.get("state") != "trial passed":
                row.update(state="failed", failure=trial.get("failure") or "trial",
                           error=(trial.get("error") or "the trial failed")[-3000:])
            else:
                rec = self.after_trial(worker, text, out / "run", None, row, 0, [], base)
                row.update({k: rec.get(k) for k in ("state", "failure", "error", "seconds", "model_calls",
                                                    "sampled_calls", "val_unparsed", "val_constant_rmse",
                                                    "val_collapsed", "val_checks")})
                row["val_rmse"] = (rec.get("val") or {}).get("rmse")
                if row.get("error"):
                    row["error"] = str(row["error"])[-3000:]
        row["seconds_total"] = round(time.time() - start, 1)
        (out / "result.json").write_text(json.dumps(row, indent=1, default=str) + "\n")
        return row

    # after the search
    def _winner(self) -> dict:
        rows = read_rows(self.path)
        winner = winner_of(rows)
        if winner is None:
            raise SystemExit("no scored candidate: nothing to train")
        return winner

    def _score_with(self, machine, worker, text, folder: Path, rel_train: str, served: str, state_rel: str | None,
                    split: str, n: int, limit: float | None) -> dict:
        """Score the program with one adapter on ``split``."""
        machine.start_serving(served, ADAPTER_PORT, rel_train, f"{rel_train}/serve.log")
        try:
            extra = ["--no-optimise", "--api-base", machine.adapter_base, "--served-name", served, "--split", split,
                     "--val-n", str(n)] + (["--state", state_rel] if state_rel else [])
            if limit is None:
                extra += ["--score-seconds", str(10 ** 6)]
            return self.program_run(worker, text, folder, "score_b", None, extra)
        finally:
            machine.stop_serving(ADAPTER_PORT)

    def two_hour(self) -> dict:
        winner = self._winner()
        out = self.out / "two_hour"
        out.mkdir(exist_ok=True)
        spg = winner["seconds"]["score"] / winner["val_n"]
        R = self.a.readings or readings_for(spg)   # --readings is for rehearsals
        plan = {"winner_round": winner["round"], "winner_candidate": winner["candidate"], "seconds_per_galaxy": spg,
                "readings": R, "readings_by_rule": readings_for(spg),
                "train_seconds": self.a.two_hour_seconds}
        (out / "plan.json").write_text(json.dumps(plan, indent=1))
        text = (self.out / winner["source_file"]).read_text()
        worker = self.workers.take(1)[0]
        machine = self.workers.machine(worker)
        rel = f"{self.rel}/two_hour"
        state_rel = None
        if winner.get("given_file") and self.given_state() is not None:
            machine.put(f"{self.rel}/given_program.json", self.given_state().read_bytes())
            state_rel = f"{self.rel}/given_program.json"
        machine.ensure_base()
        record_n = RECORD_TWO_HOUR["n"] if self.a.two_hour_record_n is None else self.a.two_hour_record_n
        record_s = self.a.two_hour_record_seconds or RECORD_TWO_HOUR["seconds"]
        self.limits["record_seconds"] = record_s   # the driver's limit for this step
        rec = self.program_run(worker, text, out / "record", "record", None,
                               ["--no-optimise", "--record-n", str(record_n), "--record-seconds", str(record_s)]
                               + (["--state", state_rel] if state_rel else []))
        plan["recording"] = rec.get("record")
        (out / "plan.json").write_text(json.dumps(plan, indent=1))
        if rec.get("state") != "recorded":
            raise SystemExit(f"recording the winner's pairs failed: {rec.get('error')}")
        import yaml

        machine.put(f"{rel}/train/train_config.yaml", yaml.safe_dump(winner["config"], sort_keys=False).encode())
        machine.stop_serving(ps.VM_ENDPOINT_PORT)
        machine.train(f"{rel}/train", f"{self.rel}/two_hour/record/record/pairs.jsonl", self.a.two_hour_seconds, R,
                      self.a.two_hour_seconds + 3600)
        got = machine.read(f"{rel}/train", ("record.json", "log_train.txt"))
        (out / "train").mkdir(exist_ok=True)
        for name, data in got.items():
            (out / "train" / name).write_bytes(data)
        if "record.json" not in got:
            raise SystemExit("the 2-hour training failed:\n" + got.get("log_train.txt", b"").decode(errors="replace")[-3000:])
        readings = []
        for k in range(1, R + 1):
            served = f"{self.model}@tb-2h-{winner['candidate']}-reading{k}"
            res = self._score_with(machine, worker, text, out / f"reading_{k:02d}", f"{rel}/train/reading_{k:02d}",
                                   served, state_rel, SECOND, self.a.second_n, None)
            ids = ((res.get("ids_read") or {}).get("val") or {})
            readings.append({"reading": k, "state": res.get("state"),
                             "n": ids.get("distinct_ids"), "ids_sha256": ids.get("sha256_of_sorted_ids"),
                             "rmse": (res.get("val") or {}).get("rmse"), "unparsed": res.get("val_unparsed"),
                             "constant_rmse": res.get("val_constant_rmse"), "collapsed": res.get("val_collapsed"),
                             "seconds_score": (res.get("seconds") or {}).get("score")})
        scored = [r for r in readings if r["rmse"] is not None]
        if not scored:
            raise SystemExit("no reading was scored")
        kept = min(scored, key=lambda r: (r["rmse"], r["reading"]))
        sums = machine.copy_adapter(f"{rel}/train/reading_{kept['reading']:02d}", out / "kept")
        cfg = machine.read(f"{rel}/train/reading_{kept['reading']:02d}", ("config.yaml",))
        if "config.yaml" in cfg:   # needed to serve the kept copy on a fresh VM
            (out / "kept" / "config.yaml").write_bytes(cfg["config.yaml"])
        for r in readings:
            if r["reading"] != kept["reading"]:
                machine.delete_folder(f"{rel}/train/reading_{r['reading']:02d}")
        result = {**plan, "readings_scored": readings, "kept_reading": kept["reading"], "kept_rmse_second_300": kept["rmse"],
                  "kept_adapter_sha256": sums, "kept_adapter_on_vm": f"{rel}/train/reading_{kept['reading']:02d}",
                  "worker": worker, "state_rel": state_rel}
        (out / "result.json").write_text(json.dumps(result, indent=1))
        return result

    def _ensure_adapter(self, machine, two: dict) -> dict:
        """Copy the kept adapter to the VM unless it is there already (compared by sha256)."""
        machine.prepare()
        rel = two["kept_adapter_on_vm"]
        sums = machine.adapter_sha256(rel)
        if sums != two["kept_adapter_sha256"]:
            kept = self.out / "two_hour" / "kept"
            if not (kept / "config.yaml").exists():   # older 2-hour runs did not keep it
                import yaml

                (kept / "config.yaml").write_text(yaml.safe_dump(self._winner()["config"], sort_keys=False))
            machine.put_adapter(kept, rel)
            sums = machine.adapter_sha256(rel)
        if sums != two["kept_adapter_sha256"]:
            raise SystemExit("refused: the adapter on the VM is not the kept one (sha256 differs)")
        return sums

    def gepa(self) -> dict:
        two = json.loads((self.out / "two_hour" / "result.json").read_text())
        winner = self._winner()
        text = (self.out / winner["source_file"]).read_text()
        out = self.out / "gepa"
        worker = self.workers.take(1)[0]
        machine = self.workers.machine(worker)
        self._ensure_adapter(machine, two)
        machine.stop_serving(ps.VM_ENDPOINT_PORT)   # one model on the GPU at a time
        rel = f"{self.rel}/gepa"
        served = f"{self.model}@tb-2h-{winner['candidate']}-reading{two['kept_reading']}"
        machine.start_serving(served, ADAPTER_PORT, two["kept_adapter_on_vm"], f"{rel}/serve.log")
        self.limits["optimise_seconds"] = 6 * 3600   # the driver's limit, GEPA itself stops at its metric calls
        token = self.gate.open(out / "gate", "variant B GEPA")
        try:
            extra = ["--no-optimise", "--gepa", "--gepa-calls", str(self.a.gepa_calls), "--gepa-train",
                     str(self.a.gepa_train), "--gepa-val", str(self.a.gepa_val), "--optimise-seconds", str(10 ** 6),
                     "--api-base", machine.adapter_base, "--served-name", served, "--split", SECOND, "--val-n", str(self.a.second_n),
                     "--score-seconds", str(10 ** 6)] + (["--state", two["state_rel"]] if two.get("state_rel") else [])
            rec = self.program_run(worker, text, out, "optimise", token, extra)
            self.gate.close(token)
            if rec.get("state") != "optimised":
                raise SystemExit(f"GEPA failed: {rec.get('error')}")
            rec = self.program_run(worker, text, out, "score", None, extra)
            kept_ids = kept_reading_ids(self.out / "two_hour", two)
            after_ids = ids_of(rec)
            same = kept_ids["ids_sha256"] is not None and kept_ids == after_ids
            before, before_is, again = two["kept_rmse_second_300"], "the kept reading's score on the second 300", None
            if not same:   # compare on the same galaxies only
                again = self.program_run(worker, text, out / "before_same_galaxies", "score_b", None,
                                         ["--no-optimise", "--api-base", machine.adapter_base, "--served-name", served,
                                          "--split", SECOND, "--val-n", str(self.a.second_n), "--score-seconds",
                                          str(10 ** 6)] + (["--state", two["state_rel"]] if two.get("state_rel") else []))
                before = (again.get("val") or {}).get("rmse")
                before_is = ("the program before GEPA scored again in this step on the galaxies of the after-scoring "
                             "(same adapter, same sampling seeds): the kept reading was on other galaxies")
        finally:
            self.gate.close(token)
            machine.stop_serving(ADAPTER_PORT)
        after = (rec.get("val") or {}).get("rmse")
        use_after = after is not None and before is not None and after <= before
        result = {"before_rmse_second_300": before, "before_is": before_is,
                  "before_used": "kept reading" if same else "scored again on the same galaxies",
                  "kept_reading_rmse": two["kept_rmse_second_300"], "kept_reading_ids": kept_ids,
                  "after_ids": after_ids,
                  "before_again_ids": ids_of(again) if again is not None else None,
                  "same_galaxies": (kept_ids if same else ids_of(again) if again is not None else None) == after_ids,
                  "after_rmse_second_300": after, "after_unparsed": rec.get("val_unparsed"),
                  "gate_calls": self.gate.stats(token)["calls"], "metric_calls_limit": self.a.gepa_calls,
                  "final_program": "after GEPA" if use_after else "before GEPA",
                  "rule": "the program after GEPA if its RMSE on the second 300 is not higher than before, else before",
                  "no_instruction_changed": instructions_of(out / "program.json") == instructions_of(
                      self.out / "winner" / "program.json"),   # the winner's state as it was scored
                  "no_instruction_changed_means": "GEPA proposed no instruction that was kept: the program after GEPA "
                                                  "has the instructions of the program before (both are scored all the same)"}
        (out / "result.json").write_text(json.dumps(result, indent=1))
        return result

    # the final scoring
    def _programs(self) -> dict:
        """Files of the program before GEPA (the winner of the search) and after it."""
        winner = self.out / "winner"
        gepa = self.out / "gepa"
        before = {"candidate.py": winner / "candidate.py", "program.json": winner / "program.json"}
        after = {"candidate.py": gepa / "candidate.py", "program.json": gepa / "program.json"}
        for prog in (before, after):
            if (winner / "stored_prompt.txt").exists():
                prog["stored_prompt.txt"] = winner / "stored_prompt.txt"
        return {"before GEPA": before, "after GEPA": after}

    def expected_gpu_hours(self) -> dict:
        """The scoring plan with its cost: seconds per galaxy on the second 300 x galaxies + one model load per run."""
        two = json.loads((self.out / "two_hour" / "result.json").read_text())
        g = json.loads((self.out / "gepa" / "result.json").read_text())
        grec = json.loads((self.out / "gepa" / "record.json").read_text())
        kept = next(r for r in two["readings_scored"] if r["reading"] == two["kept_reading"])
        spg = {"before GEPA": kept["seconds_score"] / self.a.second_n,
               "after GEPA": grec["seconds"]["score"] / self.a.second_n}
        final, other = g["final_program"], ("before GEPA" if g["final_program"] == "after GEPA" else "after GEPA")
        sizes = self.split_n()
        plan = [(final, "val", sizes["val"]), (final, "test_subset", sizes["test_subset"]),
                (final, "test", sizes["test"])]
        switch = getattr(self.a, "skip_same_other", False) or B_SKIP_SAME.exists()
        same = switch and self.same_programs(g)
        if not same:
            plan.append((other, "val", sizes["val"]))
        runs = [{"program": p, "split": sp, "n": n, "seconds_per_galaxy": round(spg[p], 4),
                 "expected_gpu_hours": round((spg[p] * n + LOAD_SECONDS) / 3600, 3)} for p, sp, n in plan]
        total = round(sum(r["expected_gpu_hours"] for r in runs), 3)
        full_test = max((r["expected_gpu_hours"] for r in runs if r["split"] == "test"), default=0.0)
        skipped = [{"program": other, "split": "val", "state": SAME_PROGRAM, "same_as": "final_val"}] if same else []
        return {"final_program": final, "other_program": other, "runs": runs, "skipped_runs": skipped,
                "expected_gpu_hours": total,
                # the guard applies to the full-test pass alone, by far the longest
                "expected_full_test_gpu_hours": full_test,
                "guard_gpu_hours": FINAL_GUARD_GPU_HOURS, "guard_on": "the full-test pass alone",
                "within_guard": full_test <= FINAL_GUARD_GPU_HOURS,
                "basis": "seconds per galaxy on the second 300 (score phase), one model load of "
                         f"{LOAD_SECONDS} s per run"}

    def same_programs(self, g: dict) -> bool:
        """GEPA changed nothing, so scoring both programs would repeat a pass."""
        if not g.get("no_instruction_changed"):
            return False
        progs = self._programs()
        a, b = progs["before GEPA"], progs["after GEPA"]
        return all(a[k].exists() and b[k].exists() and a[k].read_bytes() == b[k].read_bytes()
                   for k in ("candidate.py", "program.json"))

    def split_n(self) -> dict:
        if self.a.synthetic:   # sizes of search/program_synthetic.py
            return {"val": self.sizes["n_val"], "test_subset": 40, "test": 60}
        return SPLIT_N

    def _final_one(self, machine, served: str, key: str, run: dict, programs: dict, check_path: Path | None,
                   ids: tuple[int, int] | None = None) -> dict:
        """Score one split, or the id range ``ids`` of it, on a machine that serves the adapter."""
        part = f"_part_{ids[0]}_{ids[1]}" if ids else ""
        rel = f"{self.rel}/final/{key}{part}"
        folder = self.out / "final" / f"{key}{part}"
        machine.fresh(rel)
        for name, path in programs[run["program"]].items():
            machine.put(f"{rel}/saved/{name}", path.read_bytes())
        args = (["--score-saved", f"{rel}/saved", "--split", run["split"], "--out", f"{rel}/out"]
                + self.target_args(machine, rel) + ["--api-base", machine.adapter_base, "--served-name", served])
        if ids:
            args += ["--ids", f"{ids[0]}:{ids[1]}"]
        if run["split"] in ("test_subset", "test"):
            machine.put(f"{rel}/final_check.json", check_path.read_bytes())
            args += ["--winner-check", f"{rel}/final_check.json"]
        n = (ids[1] - ids[0]) if ids else run["n"]
        # detached, so a dropped connection does not end the pass
        machine.run_detached(args, {}, f"{rel}/log.txt", n * run["seconds_per_galaxy"] * 4 + 4200)
        self.fetch(machine, f"{rel}/out", folder)
        self.fetch(machine, rel, folder)
        rec = json.loads((folder / "record.json").read_text()) if (folder / "record.json").exists() else \
            {"state": "failed", "error": ((folder / "log.txt").read_text(errors="replace")[-3000:]
                                          if (folder / "log.txt").exists() else "no record")}
        return rec

    def _final_parts(self, first: str, served: str, run: dict, programs: dict, check_path: Path, parts: int) -> dict:
        """The full test in consecutive id ranges, each on its own VM, joined and scored here as one pass.

        Parts finished in an earlier start are reused. A clone is deleted when its part is done, any VM when its part
        fails (``ps.run_split``)."""
        from search.program_run import scored_predictions

        total = run["n"]
        pool = getattr(self.workers, "pool", None)
        if pool is not None:
            pool.wait = 3600
        ranges = ps.split_ranges(total, parts)
        k = len(ranges)
        folder = self.out / "final" / "final_test"
        events = self.out / "part_events.log" if self.a.synthetic else ps.PART_EVENTS
        two = json.loads((self.out / "two_hour" / "result.json").read_text())

        def part_folder(i):
            return self.out / "final" / f"final_test_part_{ranges[i][0]}_{ranges[i][1]}"

        def reuse(i):
            old = part_folder(i) / "record.json"
            if old.exists():
                rec = json.loads(old.read_text())
                if rec.get("state") == "done":
                    return rec
            return None

        def take(n):   # the first VM serves the adapter already
            return [first] + [w for w in self.workers.take(n) if w != first][:n - 1]

        def run_part(worker, i):
            m = self.workers.machine(worker)
            if worker == first:
                return self._final_one(m, served, "final_test", run, programs, check_path, ranges[i])
            self._ensure_adapter(m, two)
            m.stop_serving(ps.VM_ENDPOINT_PORT)
            m.start_serving(served, ADAPTER_PORT, two["kept_adapter_on_vm"], f"{self.rel}/final/serve_part.log")
            return self._final_one(m, served, "final_test", run, programs, check_path, ranges[i])

        with ps.pass_lock(folder) as alone:
            if not alone:
                return {"state": "failed", "error": f"another start of this pass holds {folder / 'split_pass.lock'}; "
                                                    "nothing done"}
            try:
                results = ps.run_split(ranges, reuse, take, run_part, self.workers, self.a.job, "full test", events)
            finally:
                if pool is not None:   # delete whatever is still up, except the first VM
                    pool.close()
                    others = [w for w in pool.members() if w != self.workers.pool_job]
                    if others:
                        pool.delete(others)
                    subprocess.run([str(REPO / "cloud" / "clone.sh"), "forget", self.workers.pool_job],
                                   capture_output=True)
            info = {"split": "test", "galaxies": total, "vms": sum(1 for r in results if not r.get("reused")
                                                                   and r.get("state") != "not run"),
                    "asked_for": parts,
                    "parts": [{"part": i + 1, "ids": list(ranges[i]), "state": results[i].get("state"),
                               "worker": f"galaxy-{results[i]['worker']}" if results[i].get("worker") else None,
                               "error": None if results[i].get("state") == "done" else
                               str(results[i].get("error") or results[i].get("state"))[-1500:],
                               "score_seconds": (results[i].get("seconds") or {}).get("score"),
                               "wall_seconds": results[i].get("part_wall_seconds"),
                               "reused": bool(results[i].get("reused"))} for i in range(k)]}
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "split_parts.json").write_text(json.dumps(info, indent=1) + "\n")
            bad = [p["part"] for p in info["parts"] if p["state"] != "done"]
            if bad:
                return {"state": "failed", "error": f"parts not done: {bad} of {k} (see {folder / 'split_parts.json'}); "
                                                    "the done parts are kept and a later --final runs only the others",
                        "split_parts": info}
        lines = []
        for i in range(k):
            lines += [ln for ln in (self.out / "final" / f"final_test_part_{ranges[i][0]}_{ranges[i][1]}" /
                                    "predictions.jsonl").read_text().splitlines() if ln.strip()]
        ids = [json.loads(ln)["id"] for ln in lines]
        merged = folder / "predictions.jsonl"
        merged.write_text("\n".join(lines) + "\n")
        result = scored_predictions("test", total, merged, synthetic=self.sizes)
        if result["ids"] != ids or len(set(ids)) != total or len(ids) != total:
            return {"state": "failed", "error": f"merge: {len(ids)} ids, {len(set(ids))} distinct, {total} wanted",
                    "split_parts": info}
        rec = {"state": "done", "split": "test", "result": result["result"], "checks": result["checks"],
               "unparsed": result["unparsed"], "constant_rmse": result["constant_rmse"], "collapsed": result["collapsed"],
               "ids_exactly_once": True, "n_ids": len(ids), "split_parts": info,
               "seconds": {"score": max(p["score_seconds"] or 0 for p in info["parts"]),
                           "score_summed_over_parts": round(sum(p["score_seconds"] or 0 for p in info["parts"]), 1)}}
        (folder / "record.json").write_text(json.dumps(rec, indent=1, default=str))
        return rec

    def full_test_check(self, results: dict, run: dict) -> dict:
        """Expected hours of the full test at the speed measured on the test subset, and the reasons to stop before it.
        Written to final/expected_full_test_measured.json."""
        sub = results.get("final_test_subset") or {}
        sec, n = sub.get("seconds_score"), sub.get("n")
        spg = sec / n if sec and n and sub.get("state") == "done" else None
        measured = round((spg * run["n"] + LOAD_SECONDS) / 3600, 3) if spg else None
        held = B_HOLD_FULL_TEST.exists() and self.a.job in B_HOLD_FULL_TEST.read_text().split()
        ceiling = accepted_ceiling(self.a.job)
        accepted = bool(getattr(self.a, "accept_measured_full_test", False)) or (
            ceiling is not None and measured is not None and measured <= ceiling)
        reasons = []
        if measured is None:
            reasons.append("no measured speed: the test-subset pass of this final did not finish")
        elif measured > FINAL_GUARD_GPU_HOURS and not accepted:
            reasons.append(f"the full-test pass is expected to take {measured} GPU-hours at the measured speed of the "
                           f"test-subset pass, more than {FINAL_GUARD_GPU_HOURS}"
                           + (f" and more than the {ceiling} accepted for this job" if ceiling is not None else ""))
        if held:
            reasons.append("runs/phase3/b_hold_full_test names this job")
        info = {"split": "test", "galaxies": run["n"], "from": "final_test_subset",
                "seconds_per_galaxy_measured": round(spg, 4) if spg else None,
                "seconds_per_galaxy_planned": run["seconds_per_galaxy"], "load_seconds": LOAD_SECONDS,
                "expected_full_test_gpu_hours_measured": measured, "guard_gpu_hours": FINAL_GUARD_GPU_HOURS,
                "within_guard": measured is not None and measured <= FINAL_GUARD_GPU_HOURS,
                "accepted_over_the_guard": accepted and measured is not None and measured > FINAL_GUARD_GPU_HOURS,
                "accepted_up_to_gpu_hours": ceiling,
                "held_by_file": held, "stopped": bool(reasons), "reasons": reasons}
        (self.out / "final" / "expected_full_test_measured.json").write_text(json.dumps(info, indent=1) + "\n")
        return info

    def final(self) -> dict:
        out = self.out / "final"
        out.mkdir(exist_ok=True)
        prev = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {}
        done_before = {k: v for k, v in (prev.get("runs") or {}).items() if v.get("state") == "done"}
        if done_before and prev.get("expected"):   # resuming: keep the first plan and the finished passes
            expected = prev["expected"]
        else:
            expected = self.expected_gpu_hours()
            (out / "expected_gpu_hours.json").write_text(json.dumps(expected, indent=1))
        if not expected["within_guard"]:
            expected = plan_over_the_guard(expected, self.a.job)   # raises unless accepted for this job
            (out / "expected_gpu_hours.json").write_text(json.dumps(expected, indent=1))
        check_path = Path(self.a.final_check) if self.a.final_check else None
        check = json.loads(check_path.read_text()) if check_path and check_path.is_file() else {}
        programs = self._programs()
        final_text = programs[expected["final_program"]]["candidate.py"].read_text()
        if check.get("passed") is not True or check.get("candidate") not in (None, candidate_hash(final_text)):
            raise SystemExit("refused: the final is scored only after its pass (--final-check <final_check.json> "
                             "with passed: true)")
        two = json.loads((self.out / "two_hour" / "result.json").read_text())
        worker = self.workers.take(1)[0]
        machine = self.workers.machine(worker)
        sums = self._ensure_adapter(machine, two)
        served = f"{self.model}@tb-final-reading{two['kept_reading']}"
        machine.stop_serving(ps.VM_ENDPOINT_PORT)
        results = dict(done_before)
        earlier = {"stopped_earlier_before_full_test": prev["stopped_before_full_test"]} \
            if prev.get("stopped_before_full_test") else {}
        machine.start_serving(served, ADAPTER_PORT, two["kept_adapter_on_vm"], f"{self.rel}/final/serve.log")
        try:
            for run in expected["runs"]:
                key = f"{'final' if run['program'] == expected['final_program'] else 'other'}_{run['split']}"
                if key in done_before:
                    continue
                if run["split"] == "test":
                    check_full = self.full_test_check(results, run)
                    if check_full["stopped"]:
                        (out / "result.json").write_text(json.dumps(
                            {"expected": expected, "runs": results, "adapter_sha256": sums,
                             "stopped_before_full_test": check_full}, indent=1))
                        print("STOP before the full-test pass: " + "; ".join(check_full["reasons"])
                              + " (final/expected_full_test_measured.json; the passes done are kept; a later --final "
                              "runs only the passes not done)", flush=True)
                        raise SystemExit(FULL_TEST_STOP_CODE)
                parts = 1
                if run["split"] == "test":   # one VM up to 3 h, two under 9 h, else four
                    h = run["expected_gpu_hours"]
                    parts = self.a.final_test_parts or (1 if h <= 3 else 2 if h < 9 else 4)
                    run["parts"] = parts
                if parts > 1:
                    rec = self._final_parts(worker, served, run, programs, check_path, parts)
                else:
                    rec = self._final_one(machine, served, key, run, programs, check_path)
                results[key] = {"program": run["program"], "split": run["split"], "state": rec.get("state"),
                                "rmse": (rec.get("result") or {}).get("rmse"), "n": (rec.get("result") or {}).get("n_galaxies"),
                                "unparsed": rec.get("unparsed"), "seconds_score": (rec.get("seconds") or {}).get("score"),
                                "parts": parts, "error": rec.get("error")}
                (out / "result.json").write_text(json.dumps({"expected": expected, "runs": results,
                                                             "adapter_sha256": sums, **earlier}, indent=1))
            for run in expected.get("skipped_runs") or []:   # same program as the final
                results[f"other_{run['split']}"] = dict(run, rmse=None, parts=0)
            (out / "result.json").write_text(json.dumps({"expected": expected, "runs": results,
                                                         "adapter_sha256": sums, **earlier}, indent=1))
        finally:
            machine.stop_serving(ADAPTER_PORT)
        return {"expected": expected, "runs": results}


FULL_TEST_STOP_CODE = 7   # exit code of a final stopped before its full test
SAME_PROGRAM = "same program as the final"   # state of the skipped pass
SPLIT_N = {"val": 2000, "test_subset": 2000, "test": 18797}   # as in vlm/splits, and the full test split
LOAD_SECONDS = 300


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", help="default runs/<job>/text_search")
    ap.add_argument("--rounds", type=int, default=ps.ROUNDS)
    ap.add_argument("--generation-size", type=int, default=ps.GENERATION_SIZE)
    ap.add_argument("--given-a", help="variant A's winner folder (its candidate_b.py holds the target replies added by "
                                      "hand); default: the single call of stage d")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-hours", type=float, default=24)
    ap.add_argument("--first-zone", type=int, default=0)
    ap.add_argument("--pool-since", type=float, default=None,
                    help="unix time: VM-hours of the pool are counted from operations that ended after it (a search "
                         "started again after an earlier attempt whose VMs had the same names)")
    ap.add_argument("--generations", type=int)
    ap.add_argument("--hold-minutes", type=float, default=60)
    ap.add_argument("--trial-n", type=int, default=LIMITS["trial_n"])
    ap.add_argument("--trial-seconds", type=float, default=LIMITS["trial_seconds"])
    ap.add_argument("--train-seconds", type=float, default=LIMITS["train_seconds"])
    ap.add_argument("--score-seconds", type=float, default=LIMITS["score_seconds"])
    ap.add_argument("--val-n", type=int, default=LIMITS["val_n"])
    ap.add_argument("--record-n", type=int, default=RECORD["n"])
    ap.add_argument("--record-seconds", type=float, default=RECORD["seconds"])
    ap.add_argument("--two-hour", action="store_true", help="after the search: the winner's 2-hour run and readings")
    ap.add_argument("--two-hour-seconds", type=float, default=TWO_HOUR_SECONDS)
    ap.add_argument("--two-hour-record-n", type=int, help="rehearsals only: training galaxies recorded for the 2-hour "
                                                          "run (default: the whole training split)")
    ap.add_argument("--two-hour-record-seconds", type=float, help="rehearsals only (default: 30 minutes)")
    ap.add_argument("--gepa", action="store_true", help="after the 2-hour run: GEPA once on the kept adapter")
    ap.add_argument("--gepa-calls", type=int, default=GEPA["calls"])
    ap.add_argument("--gepa-train", type=int, default=GEPA["train"])
    ap.add_argument("--gepa-val", type=int, default=GEPA["val"])
    ap.add_argument("--readings", type=int, help="rehearsals only: R of the 2-hour run instead of the rule's")
    ap.add_argument("--second-n", type=int, default=300, help="galaxies of the second 300 scored (rehearsals only: fewer)")
    ap.add_argument("--final", action="store_true", help="after GEPA and the reading by hand (final_check.json): the final scoring")
    ap.add_argument("--final-cost", action="store_true", help="after the final: write final_cost.json (no VM)")
    ap.add_argument("--final-test-parts", type=int, help="with --final: VMs of the full test (default: the split rule)")
    ap.add_argument("--accept-measured-full-test", action="store_true",
                    help="with --final: run the full-test pass although its measured GPU-hours are over the guard "
                         "(the record notes it)")
    ap.add_argument("--final-check", help="with --final: final_check.json (passed: true, candidate: <hash>)")
    ap.add_argument("--skip-same-other", action="store_true",
                    help="with --final: where GEPA kept no instruction and the program after it is byte for byte the "
                         "program before, the other program's pass on the validation pool is not run; its row says "
                         f"'{SAME_PROGRAM}' (also on while runs/phase3/b_skip_same_other exists)")
    ap.add_argument("--given-again", action="store_true", help="the given candidate once more, information only "
                    "(its first run left no record): given_again/, outside the 20, not eligible to win")
    ap.add_argument("--vm-job", help="a rerun on a VM made from a snapshot of a stopped VM: the VM is galaxy-tb-<vm-job> "
                                     "(own name), the files on its disk stay those of runs/tb-<job>")
    ap.add_argument("--reopen", action="store_true",
                    help="run the generations the reader dropped (program_search.REOPEN; results/"
                         "protocol_dspy_autoresearch.md, Revision 4): the first from its saved reply, a later one "
                         "proposed afresh; the winner taken again over the 20; the pool's VMs deleted after")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic-pool", type=int, default=240)
    ap.add_argument("--unparsed-share", type=float, default=0.1)
    a = ap.parse_args(argv)
    a.given = "given" if a.synthetic else None
    a.optimise_seconds = 0
    if a.synthetic:
        os.environ["PROPOSER_CMD"] = f"{sys.executable} -m search.program_synthetic propose"
        os.environ.pop("PROPOSER_CMD_IMAGES", None)
        os.environ["PROPOSER_SETTING"] = "stub proposer of the synthetic mode"
        os.environ["PROPOSER_NAME"] = "stub"
        os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    if a.given_again and not a.synthetic and not a.vm_job:
        raise SystemExit("--given-again runs on a VM of its own: give --vm-job (its VM is deleted after; the "
                         "search's pool is never touched)")
    if a.final_cost:
        out = (Path(a.out) if Path(a.out).is_absolute() else REPO / a.out) if a.out else REPO / "runs" / a.job / "text_search"
        cost = final_cost(out, a.job)
        (out / "final_cost.json").write_text(json.dumps(cost, indent=1) + "\n")
        print(json.dumps(cost))
        return cost
    step = a.two_hour or a.gepa or a.final
    if a.reopen and (step or a.given_again or a.vm_job):
        raise SystemExit("--reopen runs the search only, on the search's own pool")
    if step and not a.synthetic and not a.vm_job:
        out = (Path(a.out) if Path(a.out).is_absolute() else REPO / a.out) if a.out else REPO / "runs" / a.job / "text_search"
        summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
        if not summary.get("complete"):   # the step's VMs have the same names as the search's
            raise SystemExit(f"refused: the search of {a.job} is not complete (summary.json)")
        if a.two_hour:   # before any VM of the step exists
            wait_for_finals_gate(a.job, out)
    search = TextSearch(a)
    os.environ.setdefault("PROPOSER_LOG", str(search.out / "proposer_log.jsonl"))
    os.environ.setdefault("PROPOSER_SCRATCH", str(search.out / "proposer_scratch"))
    try:
        if a.given_again:
            try:
                result = search.given_again()
            finally:
                if not a.synthetic:
                    search.workers.delete_all()
        elif step:
            try:
                result = search.two_hour() if a.two_hour else search.gepa() if a.gepa else search.final()
            finally:
                if not a.synthetic:
                    search.workers.delete_all()
        elif a.reopen:
            try:
                result = search.run()
                result["stopped_by_gate"] = search.stopped_by_gate
            finally:
                if not a.synthetic:
                    search.workers.delete_all()
        else:
            result = search.run()
            result["stopped_by_gate"] = search.stopped_by_gate
            if not a.synthetic and (result.get("complete") or search.stopped_by_gate):
                search.workers.delete_all()
    finally:
        search.close()
    print(json.dumps(result, default=str))
    if a.final:
        missing = {k: v.get("error") for k, v in (result.get("runs") or {}).items()
                   if (v.get("parts") or 0) > 1 and v.get("state") != "done"}
        if missing:
            print(f"SPLIT PASS NOT DONE: {missing}", file=sys.stderr, flush=True)
            raise SystemExit(5)
    return result


if __name__ == "__main__":
    main()
