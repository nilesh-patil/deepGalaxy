"""One search over training files as a job on its own VMs.

    search   20 candidates in generations of up to four (``search.code_search``), starting from the files in ``FIRST``
    final    the best file trained once more for two hours, then scored on validation and test data

    python -m search.run_code_job --job cnn-search --no-launch
    python -m search.run_code_job --job cnn-search-repeat --pixi --launch-sweep --own-vms-only --final bestval

With ``--final bestval`` the final is ``search.rerun <job> bestval``: weights copied every 5 minutes, the copy with the
lowest RMSE on the validation pool kept, the kept and the last weights scored once on test data. It waits for
``runs/<job>/readings.json``, written by hand, which says where the winning file holds its weights during training. The
VM with these weights is powered off at the end, all others are deleted.

State goes to ``runs/<job>/state.json``, as in ``search.run_job``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from . import remote
from .pool import Pool
from .run_job import PY, REPO, Job, SearchStopped

FULL = dict(rounds=20, train_seconds=1200, val_n=300, final_seconds=7200, test_n=None, every=300)
# with --final bestval a rehearsal uses no test data, it only checks the stored weights on the validation pool
REHEARSAL = dict(rounds=4, train_seconds=150, val_n=40, final_seconds=150, test_n=40, every=60)
FIRST_ZONE = 3   # index in the zone list of cloud/launch.sh where a sweep starts
SWEEP_WAIT = 600   # seconds to wait when every zone refused
FIRST = {"ladder": ["cnn/rungs/convnet.py", "cnn/rungs/densenet.py"],
         "transformer": ["transformer/rungs/patch_sigmoid.py", "transformer/rungs/patch_softmax.py"]}
ARM_FLAG = {"ladder": [], "transformer": ["--arm", "transformer"]}


def launch_sweep(job: Job, hours: float, idle: int = 20):
    """Create the first VM in any zone that has a GPU, sweeping the list until one does."""
    job.save(stage="setup", state="queued")
    sweeps = 0
    while True:
        sweeps += 1
        proc = subprocess.run([str(REPO / "cloud" / "launch.sh"), job.job, str(hours), str(idle), "fallback", str(FIRST_ZONE)],
                              stdout=subprocess.PIPE, text=True)
        print(proc.stdout, flush=True)
        if proc.returncode == 0:
            break
        if proc.returncode == 3:
            raise RuntimeError("a VM with this job's name already exists")
        job.save(note=f"no zone had a GPU for the first VM, {sweeps} sweeps")
        time.sleep(SWEEP_WAIT)
    zone = re.search(r"created \S+ in (\S+)", proc.stdout)
    job.save(state="running", note=None, zone=zone.group(1) if zone else None)
    job.number("first_vm_zone", zone.group(1) if zone else None)
    job.number("first_vm_sweeps", sweeps)
    for _ in range(40):
        if subprocess.run([str(REPO / "cloud" / "ssh.sh"), job.job, "true"], capture_output=True).returncode == 0:
            break
        time.sleep(10)


def search(job: Job, b: dict, pool_size: int, arm: str = "ladder", worker_hours: float | None = None,
           instructions: str | None = None) -> dict:
    fdir = job.dir / "f"
    fdir.mkdir(exist_ok=True)
    job.save(stage="f", state="running", round=f"{len(job.candidates())}/{b['rounds']}")
    if not job.search_complete():
        pid = job.search_pid("search.code_search")
        if pid:   # started by an earlier run of this driver

            def alive():
                try:
                    os.kill(pid, 0)
                    return True
                except OSError:
                    return False
        else:
            cmd = [PY, "-m", "search.code_search", "--job", job.job, "--rounds", str(b["rounds"]),
                   "--train-seconds", str(b["train_seconds"]), "--val-n", str(b["val_n"]), "--pool", str(pool_size),
                   ] + ARM_FLAG[arm] + (["--max-hours", str(worker_hours)] if worker_hours else []) \
                + (["--instructions", instructions] if instructions else []) + ["--first"] + FIRST[arm]
            env = dict(os.environ, PROPOSER_LOG=str(fdir / "proposer_log.jsonl"))
            log = open(fdir / "log_generations.txt", "a")
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            alive = lambda: proc.poll() is None  # noqa: E731
        job.follow_search(alive)
    rows = job.candidates()
    done = [r for r in rows if r["state"] == "done"]
    if not job.search_complete():   # no winner from an unfinished search
        raise SearchStopped(f"the search stopped after {len(rows)} of {b['rounds']} candidates, see f/log_generations.txt")
    if not done:
        raise RuntimeError("the search produced no scored run, see f/log_generations.txt")
    best = min(done, key=lambda r: r["val_rmse"])
    job.save(round=f"{len(rows)}/{b['rounds']}", best_val_rmse=best["val_rmse"])
    job.number("f20_val_rmse", best["val_rmse"])
    job.number("f20_round", best["round"])
    job.number("f20_idea", best.get("idea"))
    job.number("f20_family", best.get("family"))
    job.number("f20_category", best.get("category"))
    job.number("f20_checks", best.get("val_checks"))
    job.number("f_rounds_run", len(rows))
    job.number("f_failed", sum(r["state"] != "done" for r in rows))
    job.number("f_generation_sizes", [sum(r["generation"] == g for r in rows) for g in sorted({r["generation"] for r in rows})])
    zones = {}
    for line in (fdir / "pool.jsonl").read_text().splitlines() if (fdir / "pool.jsonl").exists() else []:
        event = json.loads(line)
        if event.get("event") in ("created", "restarted") and event.get("zone"):
            zones.setdefault(event["worker"], []).append(event["zone"])
    if zones:
        job.number("worker_zones", zones)
    # the VM that trained the best file also does the long run, the others are released
    pool = Pool(job.job, pool_size, keep_alive=False)
    home = job.worker_of(best)
    going = [m for m in pool.members() if m != home]
    for m in going:
        job.attempt(f"collect {m}", lambda m=m: job.collect(None, vm=m))
    pool.delete([m for m in going if f"collect {m}" not in job.state["failed_stages"]])
    if os.environ.get("GALAXY_POOL_OWN_VMS_ONLY") == "1":   # the snapshot is not needed any more
        subprocess.run([str(REPO / "cloud" / "clone.sh"), "forget", job.job], capture_output=True)
    job.vm = home
    job.watch.clear()
    job.watch.add(home)
    job.number("f_final_vm", f"galaxy-{home}")
    return best


def final(job: Job, b: dict, best: dict, arm: str = "ladder"):
    out = f"runs/{job.job}/f/final"
    job.fresh_allowance(b["final_seconds"] / 3600 + 1.5)
    job.save(stage="f final", round="final", state="running")
    job.put((job.dir / "f" / best["source_file"]).read_text(), f"{out}/candidate.py")
    extra = f" --test-n {b['test_n']}" if b["test_n"] else ""
    job.remote_detached(f"-m cnn.harness --candidate {out}/candidate.py --out {out} "
                        f"--train-seconds {b['final_seconds']} --val-n {b['val_n']} --test{extra}"
                        + "".join(f" {x}" for x in ARM_FLAG[arm]), out)
    job.fetch(f"{out}/record.json", job.dir / "f" / "final" / "record.json")
    rec = json.loads((job.dir / "f" / "final" / "record.json").read_text())
    if rec.get("state") != "done":
        raise RuntimeError(rec.get("error") or "the long run did not finish")
    job.number("f_val_rmse", rec["val"]["rmse"])
    job.number("f_val_checks", rec.get("val_checks"))
    job.number("f_params", rec.get("params"))
    job.number("f_images_seen", rec.get("images_seen"))
    job.number("f_images_per_second", rec.get("images_per_second"))
    job.number("f_ids_read", rec.get("ids_read"))
    for key in ("transformer_check", "layer_types", "attention_sequence_lengths", "formulation_input", "formulation_output",
                "output_rule", "tokens_per_image", "sequence_length"):
        if key in rec:
            job.number(f"f_{key}", rec[key])
    job.save(last_val_rmse=rec["val"]["rmse"])
    for name, tag in (("test_subset", "f_test"), ("test", "f_full_test")):
        if name in rec:
            job.number(f"{tag}_rmse", rec[name]["rmse"])
            job.number(f"{tag}_n", rec[name]["n"])
            job.number(f"{tag}_checks", rec.get(f"{name}_checks"))


def detached(job: Job, command: str, out: str, poll: float = 60):
    """Run ``pixi run <command>`` on the job's VM, detached from ssh, and wait for its end."""
    job.ssh(f"cd ~/galaxy && mkdir -p {out} && rm -f {out}/exit && (setsid nohup bash -c '"
            f"(while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) & BEAT=$!; "
            f"{remote.PIXI} {command} > {out}/log.txt 2>&1; echo $? > {out}/exit; kill $BEAT' "
            f"> /dev/null 2>&1 < /dev/null &); sleep 1")
    while True:
        time.sleep(poll)
        try:
            text = job.ssh(f"cat ~/galaxy/{out}/exit 2>/dev/null || echo running", timeout=120).strip()
        except Exception:
            continue   # a dropped connection, the run on the VM goes on
        if text and text.splitlines()[-1] != "running":
            code = int(text.splitlines()[-1])
            break
    if code != 0:
        raise RuntimeError(f"exit {code}: " + job.ssh(f"tail -n 15 ~/galaxy/{out}/log.txt", check=False)[-1500:])


def readings_setting(job: Job) -> dict:
    """Wait for ``runs/<job>/readings.json`` and read it."""
    path = job.dir / "readings.json"
    while not path.exists():
        job.save(note="waiting for runs/<job>/readings.json: where the winning file holds its weights while it trains")
        time.sleep(60)
    from .code_search import gate_held
    while gate_held():   # no new two-hour run while the GPU-hour gate is closed
        job.save(note="held at the GPU-hour gate before the two-hour run")
        time.sleep(300)
    job.save(note=None)
    setting = json.loads(path.read_text())
    if not {"every_seconds", "weights_in", "state_in", "why"} <= set(setting):
        raise RuntimeError("readings.json needs every_seconds, weights_in, state_in and why")
    return setting


def bestval(job: Job, b: dict, arm: str = "ladder"):
    """The best-validation run of the winning file, then the scoring of its kept and last weights."""
    from . import export

    setting = readings_setting(job)
    if b is FULL and setting["every_seconds"] != b["every"]:
        raise RuntimeError(f"readings every {setting['every_seconds']} s; the protocol takes them every {b['every']} s")
    job.save(stage="f_bestval", round="bestval", state="running")
    job.exclude = "--exclude='*/readings/*.npz'"   # the stored weights stay on the VM
    if not export.export_job(job.job):   # the two-hour run starts from the exported records
        raise RuntimeError("the job's records could not be exported")
    src = export.RESULTS / "jobs" / job.job   # GALAXY_RESULTS in a rehearsal, to leave results/ alone
    for name in ("final/candidate.py", "final/readings.json"):
        if not (src / name).exists():
            raise RuntimeError(f"jobs/<job>/{name} is missing after the export")
    files = subprocess.Popen(["tar", "czf", "-", "-C", str(export.RESULTS), f"jobs/{job.job}/job.json", f"jobs/{job.job}/final"],
                             stdout=subprocess.PIPE)
    subprocess.run([str(REPO / "cloud" / "ssh.sh"), job.vm, "mkdir -p ~/galaxy/results && tar xzf - -C ~/galaxy/results"],
                   stdin=files.stdout, check=True, capture_output=True)
    if files.wait() != 0:
        raise RuntimeError("copying the job's records to its VM failed")
    run, stored = f"runs/{job.job}/f_bestval", f"runs/{job.job}/f_bestval_stored"
    seconds = f" --seconds {b['final_seconds']} --every {b['every']}" if b is REHEARSAL else ""
    rehearsal = b is REHEARSAL
    if not job.got("f_bestval_trained"):
        job.fresh_allowance(b["final_seconds"] / 3600 + 1.5)
        detached(job, f"-e jax rerun-ladder {job.job} bestval --val-n {b['val_n']} --out {run}{seconds}", run + "_driver")
        job.number("f_bestval_trained", True)
    job.save(stage="f_bestval scoring", state="running")
    if not job.got("f_bestval_scored"):
        tests = "" if rehearsal else " --test --full-test"   # no test data in a rehearsal
        detached(job, f"-e jax rerun-ladder {job.job} bestval --stored {run} --val-n {b['val_n']}{tests} --out {stored}",
                 stored + "_driver")
        job.number("f_bestval_scored", "kept and last weights, test subset and test split" if not rehearsal
                   else "rehearsal: stored weights rebuilt and checked on the validation pool, no test data")
    job.attempt("collect", lambda: job.collect(None))
    export.export_job(job.job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="cnn-search")
    ap.add_argument("--max-hours", type=float, default=16)
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--rehearsal", action="store_true", help="tiny budgets, to test the whole path")
    ap.add_argument("--no-launch", action="store_true", help="the first VM exists and is set up")
    ap.add_argument("--keep-vm", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--arm", choices=sorted(FIRST), default="ladder",
                    help="ladder: the open model search; transformer: the formulation search for a plain transformer")
    ap.add_argument("--no-first-vm", action="store_true",
                    help="do not wait for galaxy-<job>: the search runs on whatever workers the pool gets (handed over by "
                         "other jobs when no zone has a GPU to give); galaxy-<job> joins the pool if it appears later")
    ap.add_argument("--pixi", action="store_true",
                    help="from here on every run on the job's VMs is a pixi task from the lock file (remembered for the job)")
    ap.add_argument("--final", choices=("last", "bestval"), default="last",
                    help="after the search: last = the two-hour run scored with its last weights (the earlier searches); "
                         "bestval = the two-hour best-validation run, kept and last weights scored once on test data")
    ap.add_argument("--launch-sweep", action="store_true",
                    help="create the first VM by sweeping the whole zone list, ten minutes between sweeps")
    ap.add_argument("--own-vms-only", action="store_true",
                    help="the pool neither takes VMs other jobs let go nor hands its own to other jobs")
    ap.add_argument("--instructions-file", help="the search's requests are made by the proposer program with these instructions "
                    "(search/proposer_program.py); without it, the plain request text")
    ap.add_argument("--worker-hours", type=float, help="maximum run time of the pool's further workers (default: the search's 12)")
    a = ap.parse_args()
    if a.own_vms_only:
        os.environ["GALAXY_POOL_OWN_VMS_ONLY"] = "1"   # read by this pool and by the search process

    if a.pixi:
        remote.mark_pixi(a.job)
    b = REHEARSAL if a.rehearsal else FULL
    kind = "open model search" if a.arm == "ladder" else "formulation search for a plain transformer"
    job = Job(a.job, kind, b, 0, a.max_hours, a.resume, a.pool)
    try:
        if a.no_first_vm:
            job.watch.clear()   # no VM of its own to keep awake
            job.number("first_vm", "none: started on workers handed over by other jobs, no zone had a GPU to give")
        elif remote.uses_pixi(a.job):   # set up the first VM, the workers are cloned from its disk
            if a.launch_sweep and not (a.resume or a.no_launch):
                launch_sweep(job, a.max_hours)
            elif not (a.resume or a.no_launch):
                job.setup(launch=True)
            subprocess.run([str(REPO / "cloud" / "push.sh"), a.job], check=True, capture_output=True)
            job.ssh(remote.setup_command(a.job, "jax"), timeout=3600)
        elif not (a.resume or a.no_launch):
            job.setup(launch=True)
            job.ssh("VIRTUAL_ENV=$HOME/env $HOME/.local/bin/uv pip install -q -r ~/galaxy/cloud/requirements-cnn.txt && "
                    "VIRTUAL_ENV=$HOME/env $HOME/.local/bin/uv pip freeze > ~/galaxy/runs/pip_freeze.txt", timeout=1800)
        elif not a.resume:
            subprocess.run([str(REPO / "cloud" / "push.sh"), a.job], check=True, capture_output=True)
            job.ssh("VIRTUAL_ENV=$HOME/env $HOME/.local/bin/uv pip freeze > ~/galaxy/runs/pip_freeze.txt", timeout=600)
        stop = threading.Event()
        threading.Thread(target=job.keep_alive, args=(stop,), daemon=True).start()
        try:
            if a.instructions_file:
                job.number("proposer_instructions", {"file": a.instructions_file, "sha256": hashlib.sha256(
                    Path(a.instructions_file).read_bytes()).hexdigest()[:16]})
            best = search(job, b, a.pool, a.arm, a.worker_hours, a.instructions_file)
            if a.final == "bestval":
                job.attempt("f_bestval", lambda: bestval(job, b, a.arm))
            elif not job.got("f_val_rmse"):
                job.attempt("f final", lambda: final(job, b, best, a.arm))
            job.attempt("collect", lambda: job.collect(None))
        finally:
            stop.set()
        job.save(stage="done", state="partial" if job.state["failed_stages"] else "done", round=None)
    except BaseException as exc:
        job.save(state="failed", error=str(exc)[-2000:])
        raise
    if a.keep_vm:
        return
    members = job.pool_members()
    if a.final == "bestval" and job.state["state"] == "done":
        # the VM holds the kept and last weights, so power it off and delete the workers' snapshot only
        for vm in members:
            subprocess.run([str(REPO / "cloud" / "ssh.sh"), vm, "touch /var/run/galaxy/done"], capture_output=True)
        subprocess.run([str(REPO / "cloud" / "clone.sh"), "forget", a.job])
        job.save(vm="powered off, kept: it holds the weights of the best-validation run")
    elif job.state["state"] == "done":
        Pool(a.job, a.pool, keep_alive=False).delete(members)   # or handed to a job that waits for a worker
        subprocess.run([str(REPO / "cloud" / "clone.sh"), "forget", a.job])
        job.save(vm="deleted")
    else:
        for vm in members:
            subprocess.run([str(REPO / "cloud" / "ssh.sh"), vm, "touch /var/run/galaxy/done"], capture_output=True)


if __name__ == "__main__":
    main()
