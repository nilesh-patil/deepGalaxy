"""Optimise the instructions of the proposer program with ``dspy.GEPA``, once per file search.

    python -m search.proposer_gepa --job cnn-search-dspy        states of cnn-search, ladder arm
    python -m search.proposer_gepa --job tf-search-dspy         states of tf-search, transformer arm
    python -m search.proposer_gepa --job <job> --rehearsal      two states, three 60-second runs, one VM

The rules are in ``results/protocol_dspy_autoresearch.md``, variant C. GEPA starts from the request text of the plain
search and trains on one state per generation of the earlier search. A metric call asks for one file at one state,
trains it for 300 seconds on a trial VM and scores the 1,700 galaxies of the validation pool outside the first 300. The
value is (c - r) / (c - 0.17), clipped to [0, 1], with r the RMSE of the run and c that of the training means. It is 0
without a usable file or score.

The budget is 60 calls that reach training and 10 GPU-hours. The protocol means the run time of those calls, while
``Budget`` counts the up-time of the trial VMs, set-up included. Calls beyond the budget get no run and the value 0.

Writes the instructions, candidates, calls and ``record.json`` to ``runs/<job>/proposer/``, and a scrubbed copy to
``results/jobs/<job>/proposer/``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import proposer_program as pp
from . import remote
from .scrub_names import for_proposer

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")
NETWORK = {"cnn-search-dspy": "cnn-search", "tf-search-dspy": "tf-search"}
TRIAL_JOB = {"cnn-search": "cs-trial-cnn", "tf-search": "cs-trial-tf"}
FULL = dict(calls=60, gpu_hours=10.0, train_seconds=300, states=None, minibatch=3, pool=4, threads=4)
REHEARSAL = dict(calls=3, gpu_hours=0.5, train_seconds=60, states=2, minibatch=1, pool=1, threads=1)
SCALE = 0.17          # fixed scale of the value (protocol, variant C)
SUBSET = 300          # the first 300 select the searches' winners and stay out of the value
MIN_RUN_SECONDS = 600
SWEEP_WAIT = 600
FIRST_ZONE = 3


# value of a run
def pool_labels() -> tuple[np.ndarray, np.ndarray]:
    """Targets (2000, 30) and votes (2000, 10) in the order of ``vlm/splits/val_ids.txt``."""
    from vlm import data

    table = data.load_labels("train").set_index("id_str")
    rows = table.loc[data.read_val_ids()]
    return (rows[data.FRACTION_COLUMNS].to_numpy(dtype=np.float32), rows[data.VOTES_COLUMNS].to_numpy(dtype=np.int32))


def value_of(pred: np.ndarray, targets: np.ndarray, votes: np.ndarray, means: np.ndarray) -> dict:
    from vlm.score import score

    if pred.shape != targets.shape:
        raise ValueError(f"predictions of shape {pred.shape}, the pool has {targets.shape}")
    rest = slice(SUBSET, None)
    r = float(score(pred[rest], targets[rest], votes[rest])["rmse"])
    c = float(score(np.tile(means, (targets.shape[0] - SUBSET, 1)), targets[rest], votes[rest])["rmse"])
    return {"r": r, "c": c, "value": float(np.clip((c - r) / (c - SCALE), 0.0, 1.0)), "n": targets.shape[0] - SUBSET}


# budget
class Budget:
    """Limits the training runs and the GPU-hours, and serves as GEPA's stop condition.

    ``meter`` gives the up-time of the trial VMs. Without it (tests) the run seconds count.
    """

    def __init__(self, calls: int, gpu_hours: float, done_runs: int = 0, done_seconds: float = 0.0, meter=None):
        self.calls, self.seconds_limit = calls, gpu_hours * 3600
        self.runs, self.seconds, self.running, self.longest = done_runs, done_seconds, 0, 0.0
        self.meter = meter   # () -> (up-time in seconds of all trial VMs, number of VMs up now)
        self.stopped_because: str | None = None
        self.lock = threading.Lock()

    def projected(self, more_runs: int) -> tuple[float, str]:
        """GPU seconds if ``more_runs`` more runs start, and a text for the log.

        With a meter every VM that is up is charged for one more run.
        """
        each = max(self.longest, MIN_RUN_SECONDS)
        if self.meter is not None:
            up, live = self.meter()
            return up + max(live, 1) * each, f"VM up-time {up / 3600:.2f} h on {live} trial VMs"
        return self.seconds + (self.running + more_runs) * each, f"{self.seconds / 3600:.2f} h of runs, {self.running} going"

    def start(self) -> bool:
        with self.lock:
            if self.stopped_because:
                return False
            if self.runs >= self.calls:
                self.stopped_because = self.stopped_because or f"{self.calls} runs reached training"
                return False
            total, said = self.projected(1)
            if total > self.seconds_limit:
                self.stopped_because = self.stopped_because or (
                    f"GPU-hours: {said}; another run would not fit in {self.seconds_limit / 3600:g}")
                return False
            self.runs += 1
            self.running += 1
            return True

    def end(self, seconds: float):
        with self.lock:
            self.running -= 1
            self.seconds += seconds
            self.longest = max(self.longest, seconds)

    def __call__(self, gepa_state=None) -> bool:   # the stopper protocol of gepa
        with self.lock:
            if self.stopped_because:
                return True
            if self.runs >= self.calls:
                self.stopped_because = f"{self.calls} runs reached training"
            else:
                total, said = self.projected(0 if self.meter is None else 1)
                if total > self.seconds_limit:
                    self.stopped_because = f"GPU-hours: {said}; another run would not fit in {self.seconds_limit / 3600:g}"
            return self.stopped_because is not None


# trial runs
class Trials:
    """The trial VMs of one optimisation, in a pool that shares none with other jobs."""

    def __init__(self, trial_job: str, size: int, arm: str, train_seconds: float, out: Path, hours: float):
        os.environ["GALAXY_POOL_OWN_VMS_ONLY"] = "1"
        from .pool import Pool

        self.job, self.size, self.arm, self.train_seconds, self.out, self.hours = trial_job, size, arm, train_seconds, out, hours
        remote.mark_pixi(trial_job)
        self.pool = Pool(trial_job, size, hours, prepare=remote.setup_command(trial_job, "jax"))
        self.free: queue.Queue = queue.Queue()
        self.known: set[str] = set()
        self.closed = threading.Event()
        self.zones = self.read_zones()
        self._seen: dict = {}
        self._up = (0.0, 0)

    def uptime(self) -> tuple[float, int]:
        """(up-time in seconds of all trial VMs, number up now), asked at most once a minute."""
        now = time.time()
        if now - getattr(self, "_asked", 0.0) < 60:
            return self._up
        from datetime import datetime, timezone

        # the filter takes no groups, so the names are matched again below
        proc = subprocess.run(["gcloud", "compute", "instances", "list", f"--filter=name ~ ^galaxy-{self.job}",
                               "--format=json(name,status,lastStartTimestamp,lastStopTimestamp)"], capture_output=True, text=True)
        if proc.returncode == 0:
            live = 0
            for vm in json.loads(proc.stdout or "[]"):
                if not re.fullmatch(rf"galaxy-{re.escape(self.job)}(-w[0-9]+)?", vm.get("name", "")) or not vm.get("lastStartTimestamp"):
                    continue
                start = datetime.fromisoformat(vm["lastStartTimestamp"]).timestamp()
                stop = vm.get("lastStopTimestamp")
                stop = datetime.fromisoformat(stop).timestamp() if stop else None
                up = vm.get("status") in ("RUNNING", "STAGING", "PROVISIONING") or stop is None or stop < start
                end = now if up else stop
                live += up
                key = (vm["name"], start)
                self._seen[key] = max(self._seen.get(key, 0.0), end - start)
            self._up = (sum(self._seen.values()), live)
            self._asked = now
            (self.out / "trial_vm_uptime.json").write_text(json.dumps(
                {"hours": round(self._up[0] / 3600, 3), "note": "start to stop of every trial VM, set-up and waits included"}, indent=1) + "\n")
        return self._up

    def read_zones(self) -> dict:
        path = self.out / "trial_vms.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def note_zone(self, slot: str, zone: str | None):
        self.zones[slot] = zone
        (self.out / "trial_vms.json").write_text(json.dumps(self.zones, indent=1) + "\n")

    def slot(self, vm: str) -> str:
        return "trial VM 1" if vm == self.job else f"trial VM {vm.rsplit('-w', 1)[1]}"

    def ssh(self, vm: str, command: str, stdin: bytes | None = None, timeout: float | None = None):
        return subprocess.run([str(REPO / "cloud" / "ssh.sh"), vm, command], input=stdin, capture_output=True, timeout=timeout)

    def first_vm(self):
        from .pool import group_vms

        if self.job not in group_vms():
            sweeps = 0
            while True:
                sweeps += 1
                proc = subprocess.run([str(REPO / "cloud" / "launch.sh"), self.job, str(self.hours), "20", "fallback", str(FIRST_ZONE)],
                                      stdout=subprocess.PIPE, text=True)
                if proc.returncode == 0:
                    break
                if proc.returncode == 3:
                    raise RuntimeError(f"galaxy-{self.job} exists already")
                print(f"no zone had a GPU for the first trial VM ({sweeps} sweeps)", flush=True)
                time.sleep(SWEEP_WAIT)
            zone = re.search(r"created \S+ in (\S+)", proc.stdout)
            self.note_zone("trial VM 1", zone.group(1) if zone else None)
            for _ in range(60):
                if self.ssh(self.job, "true").returncode == 0:
                    break
                time.sleep(10)
        subprocess.run([str(REPO / "cloud" / "push.sh"), self.job], check=True, capture_output=True)
        proc = self.ssh(self.job, remote.setup_command(self.job, "jax"), timeout=3600)
        if proc.returncode != 0:
            raise RuntimeError("setting up the first trial VM failed: " + proc.stdout.decode(errors="replace")[-800:])

    def start(self):
        self.first_vm()
        for vm in self.pool.take(self.size):
            self.add(vm)
        threading.Thread(target=self.watch, daemon=True).start()

    def add(self, vm: str):
        if vm not in self.known:
            self.known.add(vm)
            self.free.put(vm)
            if self.slot(vm) not in self.zones:
                self.note_zone(self.slot(vm), self.pool.members().get(vm, ("?", ""))[0])

    def watch(self):
        """Adds workers that come up later and keeps the heartbeats fresh."""
        while not self.closed.wait(170):
            try:
                self.pool.grow(self.size)
                for vm in self.pool.free():
                    self.add(vm)
            except Exception as exc:   # the cloud API can be out of reach for a while
                print(f"pool check failed: {exc}", flush=True)

    def run(self, call: int, source: str) -> dict:
        """Train one file on the next free VM and score it on the whole validation pool."""
        for vm_tries in range(3):   # two failed connections, then another VM
            vm = self.free.get()
            gone = False
            try:
                for attempt in range(2):
                    try:
                        return dict(self._run(vm, call, source, attempt + 2 * vm_tries), vm_slot=self.slot(vm))
                    except ConnectionError as exc:   # no fault of the file, try once more
                        if attempt:
                            gone = True
                            last = exc
                        else:
                            time.sleep(60)
            finally:
                if gone:
                    self.known.discard(vm)   # joins again once the pool reports it running
                else:
                    self.free.put(vm)
        raise RuntimeError(f"no answer from three trial VMs: {last}")

    def _run(self, vm: str, call: int, source: str, attempt: int) -> dict:
        folder = f"runs/{self.job}/calls/call_{call:03d}" + (f"_again{attempt}" if attempt else "")
        put = self.ssh(vm, f"mkdir -p ~/galaxy/{folder} && cat > ~/galaxy/{folder}/candidate.py", stdin=source.encode(), timeout=300)
        if put.returncode != 0:
            raise ConnectionError(put.stderr.decode(errors="replace")[-500:] or "could not write the file")
        limit = int(self.train_seconds + 1200)
        arm = " --arm transformer" if self.arm == "transformer" else ""
        cmd = (f"cd ~/galaxy || exit 9; (while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) > /dev/null 2>&1 & BEAT=$!; "
               f"S=$(date +%s.%N); timeout -k 30 {limit} "
               + remote.python(self.job, f"-m cnn.harness --candidate {folder}/candidate.py --out {folder} "
                                         f"--train-seconds {self.train_seconds} --val-n 2000{arm}")
               + f" > {folder}/log.txt 2>&1; RC=$?; E=$(date +%s.%N); kill $BEAT; "
               f"echo HARNESS-RC=$RC START=$S END=$E; cat {folder}/record.json 2>/dev/null; echo; echo PRED-B64; "
               f"base64 -w0 {folder}/val_pred.npy 2>/dev/null; echo; echo LOG-TAIL; tail -n 25 {folder}/log.txt")
        try:
            proc = self.ssh(vm, cmd, timeout=limit + 900)
        except subprocess.TimeoutExpired as exc:
            raise ConnectionError("no answer from the VM within the time limit") from exc
        text = proc.stdout.decode(errors="replace")
        m = re.search(r"HARNESS-RC=(-?\d+) START=([\d.]+) END=([\d.]+)", text)
        if not m:
            raise ConnectionError(proc.stderr.decode(errors="replace")[-800:] or "no answer from the VM")
        seconds = float(m.group(3)) - float(m.group(2))
        body = text[m.end():]
        head, _, rest = body.partition("PRED-B64")
        b64, _, tail = rest.partition("LOG-TAIL")
        try:
            rec = json.loads(head[head.index("{"):])
        except ValueError:
            rec = {"state": "failed"}
        out = {"gpu_seconds": round(seconds, 1), "harness_exit": int(m.group(1)), "record": rec}
        if rec.get("state") != "done":
            out["failure"] = ((rec.get("error") or f"exit {m.group(1)}") + "\n" + tail[-1500:]).strip()
            return out
        try:
            out["pred"] = np.load(io.BytesIO(base64.b64decode(b64.strip())))
        except Exception as exc:
            out["failure"] = f"the run's predictions on the validation pool could not be read: {exc}"
        return out

    def close(self, delete: bool = True):
        self.closed.set()
        self.pool.close()
        if delete:   # all results are copied back already
            members = list(self.pool.members())
            self.pool.delete(members)
            subprocess.run([str(REPO / "cloud" / "clone.sh"), "forget", self.job], capture_output=True)


# metric
def first_file(reply: str) -> str | None:
    from .code_search import parse_reply

    found = parse_reply(reply or "")
    return found[0][0] if found else None


class Metric:
    """The GEPA metric. DSPy asks twice per reply, so results are stored by (state, reply)."""

    def __init__(self, out: Path, trials: Trials | None, budget: Budget, arm: str, labels, means):
        self.out, self.trials, self.budget, self.arm = out, trials, budget, arm
        self.targets, self.votes = labels
        self.means = means
        self.lock = threading.Lock()
        self.memo: dict[str, dict] = {}
        self.calls_dir = out / "calls"
        self.calls_dir.mkdir(parents=True, exist_ok=True)
        for f in sorted(self.calls_dir.glob("call_*.json")):   # calls from an earlier start
            row = json.loads(f.read_text())
            self.memo[row["key"]] = row
        self.next_call = len(self.memo) + 1

    def key(self, state: str, reply: str) -> str:
        return hashlib.sha256((state + "\n" + (reply or "")).encode()).hexdigest()[:20]

    def __call__(self, gold, pred, trace=None, pred_name=None, pred_trace=None):
        import dspy

        reply = getattr(pred, "reply", "") or ""
        row = self.evaluate(gold.state, reply, getattr(pred, "instructions", None))
        return dspy.Prediction(score=row["value"], feedback=row["feedback"])

    def evaluate(self, state: str, reply: str, instructions: str | None) -> dict:
        k = self.key(state, reply)
        with self.lock:
            if k in self.memo:
                return self.memo[k]
            call = self.next_call
            self.next_call += 1
        row = {"call": call, "key": k, "state": state,
               "instructions_sha256": hashlib.sha256((instructions or "").encode()).hexdigest()[:16] if instructions else None,
               "reply_chars": len(reply), "value": 0.0, "r": None, "c": None, "failure": None, "images_seen": None,
               "gpu_seconds": None, "reached_training": False}
        text = first_file(reply)
        if text is None:
            row["failure"] = "the reply holds no complete file"
        else:
            from cnn.harness import check_source, declared

            (self.calls_dir / f"call_{call:03d}.py").write_text(text)
            row["file"] = f"calls/call_{call:03d}.py"
            row["file_sha256"] = hashlib.sha256(text.encode()).hexdigest()[:16]
            row["declared"] = {key: str(v)[:300] for key, v in declared(text, self.arm).items()}
            problems = check_source(text, self.arm)
            if problems:
                row["failure"] = "refused by the source check: " + "; ".join(problems)
            elif not self.budget.start():
                row["failure"] = "not run: budget (" + (self.budget.stopped_because or "") + ")"
                row["not_run_budget"] = True
            else:
                row["reached_training"] = True
                try:
                    got = self.trials.run(call, text)
                except Exception as exc:
                    got = {"gpu_seconds": None, "failure": f"the trial run could not be made: {str(exc)[-600:]}"}
                self.budget.end(got.get("gpu_seconds") or 0.0)
                rec = got.get("record") or {}
                row.update(gpu_seconds=got.get("gpu_seconds"), vm_slot=got.get("vm_slot"), images_seen=rec.get("images_seen"),
                           train_seconds=rec.get("train_seconds"), params=rec.get("params"),
                           val_pool_rmse_2000=(rec.get("val") or {}).get("rmse"))
                if got.get("failure"):
                    row["failure"] = got["failure"][-1500:]
                else:
                    v = value_of(got["pred"], self.targets, self.votes, self.means)
                    row.update(r=v["r"], c=v["c"], value=v["value"], n_scored=v["n"])
                    np.save(self.calls_dir / f"call_{call:03d}_val_pool_pred.npy", got["pred"].astype(np.float32))
        if row["failure"]:
            row["value"] = 0.0
        feedback = f"value {row['value']:.4f}"
        if row["r"] is not None:
            feedback += f"; r = {row['r']:.4f} (RMSE on the 1,700 validation galaxies outside the 300)"
        if row["images_seen"] is not None:
            feedback += f"; the run saw {row['images_seen']} images in its {self_seconds(self.trials)} s"
        if row["failure"]:
            feedback += f"; failure: {for_proposer(row['failure'][-1200:])}"   # the reflection model must not see names
        row["feedback"] = feedback
        with self.lock:
            self.memo[k] = row
            (self.calls_dir / f"call_{call:03d}.json").write_text(json.dumps(row, indent=1) + "\n")
        return row


def self_seconds(trials: Trials | None) -> str:
    return f"{trials.train_seconds:g}" if trials else "?"


# optimisation
def examples(job: str, n: int | None):
    import dspy

    found = pp.states(job)
    if n:
        found = found[-n:]   # the last states have the longest history
    return found, [dspy.Example(state=s["state"], **s["inputs"]).with_inputs(*pp.FIELDS) for s in found]


def choose(scores: list[float]) -> tuple[int, bool]:
    """The candidate with the highest mean value, the earlier on ties, and whether it beats the start (candidate 0)."""
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    return (best, True) if scores[best] > scores[0] else (0, False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=sorted(NETWORK) + ["cs-rehearsal-dspy"])
    ap.add_argument("--network", help="the earlier search whose states are used (default: from the job name)")
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--hours", type=float, default=16, help="maximum run time of the trial VMs")
    ap.add_argument("--keep-vms", action="store_true")
    ap.add_argument("--finish", metavar="REASON", help="the budget is spent (REASON): resume GEPA from its saved state in "
                    "runs/<job>/gepa, start no trial run, write the records and delete the trial VMs")
    a = ap.parse_args()
    import dspy

    from vlm import data

    b = REHEARSAL if a.rehearsal else FULL
    network = a.network or NETWORK[a.job]
    arm = pp.ARM_OF[network]
    out = REPO / "runs" / a.job / "proposer"
    out.mkdir(parents=True, exist_ok=True)
    found, exs = examples(network, b["states"])
    start = pp.texts(arm)["ask"]
    (out / "instructions_start.txt").write_text(start)
    (out / "states.json").write_text(json.dumps([{k: v for k, v in s.items() if k != "inputs"} for s in found], indent=1) + "\n")

    trials = Trials(TRIAL_JOB[network] if not a.rehearsal else "cs-trial-rehearsal", b["pool"], arm, b["train_seconds"], out, a.hours)
    labels = REPO / "runs" / a.job / "pool_labels.npz"   # read in a separate process,
    if not labels.exists():                               # which needs a few GB for a moment
        subprocess.run([sys.executable, "-c", "import numpy as np, sys; from search.proposer_gepa import pool_labels; "
                        "t, v = pool_labels(); np.savez(sys.argv[1], targets=t, votes=v)", str(labels)], cwd=REPO, check=True)
    with np.load(labels) as z:
        pool = (z["targets"], z["votes"])
    budget = Budget(b["calls"], b["gpu_hours"], meter=trials.uptime)
    if a.finish:
        budget.stopped_because = a.finish
    metric = Metric(out, trials, budget, arm, pool, data.train_answer_means())
    done = [r for r in metric.memo.values() if r.get("reached_training")]
    metric.budget.runs, metric.budget.seconds = len(done), sum(r.get("gpu_seconds") or 0 for r in done)
    if not a.finish:
        trials.start()

    from .reflect import reflection_lm

    dspy.configure(lm=pp.program_lm())
    student = pp.program(start)
    gepa = dspy.GEPA(metric=metric, max_metric_calls=100000, reflection_lm=reflection_lm(),
                     reflection_minibatch_size=b["minibatch"], candidate_selection_strategy="pareto", use_merge=False,
                     num_threads=b["threads"], track_stats=True, log_dir=str(REPO / "runs" / a.job / "gepa"), seed=0,
                     warn_on_score_mismatch=False, gepa_kwargs={"stop_callbacks": [metric.budget]})
    try:
        optimised = gepa.compile(student, trainset=exs, valset=exs)
    finally:
        trials._asked = 0.0
        uptime_hours = round(trials.uptime()[0] / 3600, 3)   # before the VMs are deleted
        trials.close(delete=not a.keep_vms)
    res = optimised.detailed_results
    texts = [c.propose.signature.instructions for c in res.candidates]
    scores = [float(s) for s in res.val_aggregate_scores]
    chosen, improved = choose(scores)
    used = texts[chosen] if improved else start
    (out / "instructions_used.txt").write_text(used if used.endswith("\n") else used + "\n")
    cands = []
    for i, (t, s) in enumerate(zip(texts, scores)):
        per = res.val_subscores[i] if hasattr(res, "val_subscores") else None
        cands.append({"candidate": i, "mean_value_over_states": s, "values_per_state": per,
                      "parents": res.parents[i] if getattr(res, "parents", None) else None,
                      "instructions_sha256": hashlib.sha256(t.encode()).hexdigest()[:16], "instructions": t})
    (out / "candidates.json").write_text(json.dumps(cands, indent=1) + "\n")
    rows = sorted(metric.memo.values(), key=lambda r: r["call"])
    ran = [r for r in rows if r["reached_training"]]
    record = {"network": network, "states": [s["state"] for s in found], "budget": {k: b[k] for k in ("calls", "gpu_hours", "train_seconds")},
              "metric_calls": len(rows), "calls_reaching_training": len(ran),
              "gpu_hours_of_those_runs": round(sum(r.get("gpu_seconds") or 0 for r in ran) / 3600, 3),
              "trial_vm_uptime_hours": uptime_hours,
              "calls_not_run_for_the_budget": sum(bool(r.get("not_run_budget")) for r in rows),
              "stopped_because": metric.budget.stopped_because or "GEPA ended on its own",
              "candidates": len(texts), "chosen_candidate": chosen if improved else 0,
              "instructions_used": "optimised (GEPA candidate %d)" % chosen if improved else
                                   "the starting instructions: no candidate's mean value was above theirs",
              "mean_value_starting": scores[0], "mean_value_used": scores[chosen] if improved else scores[0],
              "scale": SCALE, "validation_galaxies_in_the_value": "the 1,700 of the pool outside the first 300",
              "versions": {name: importlib.metadata.version(name) for name in ("dspy", "gepa")},
              "proposer": os.environ.get("PROPOSER_NAME", "unnamed"),
              "proposer_setting": os.environ.get("PROPOSER_SETTING", "not stated"),
              "reflection_minibatch_size": b["minibatch"], "threads": b["threads"], "trial_vms": b["pool"]}
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    (out / "calls.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "key"}) + "\n" for r in rows))
    if not a.rehearsal or os.environ.get("GALAXY_RESULTS"):
        from .export import copy_proposer

        copy_proposer(out, RESULTS / "jobs" / a.job / "proposer")   # without user, VM and project names
    print(json.dumps({k: record[k] for k in ("calls_reaching_training", "gpu_hours_of_those_runs", "stopped_because", "instructions_used")}))


if __name__ == "__main__":
    main()
