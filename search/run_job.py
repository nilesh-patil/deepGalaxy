"""Run one model through its stages on Google Cloud VMs.

    python -m search.run_job --job qwen35-08b --model qwen3.5-0.8b
    python -m search.run_job --job smoke --model qwen3.5-0.8b --rehearsal --no-launch --keep-vm

    o  as shipped        base model with the seed prompt
    d  prompt optimised  dspy.GEPA on the base model
    f  fine-tuned        config search of 20 runs of 20 minutes, then the winning config from scratch for two hours
                         (the best 20-minute run is kept as ``f20``)
    b  both              dspy.GEPA on the two-hour adapter, or on the best text-route adapter if a head won
    p  linear-probe      image encoders (``encoders/``) only, in place of o, d and b: the head, a small MLP, trained on
                         the frozen encoder for one run of the search's budget. Not comparable to ``o``.

Each stage is scored on ``test_subset``, a regression-head final also on the full test split.

The driver works over ssh on ``galaxy-<job>`` and up to three clones of it (``search/pool.py``,
``search/batch_search.py``) and keeps its progress in ``runs/<job>/state.json``. Stage d runs beside the search. A
failed stage does not stop the later ones. At the end the VMs are deleted, or powered off if a stage failed.
``--resume`` skips finished stages and waits for work that is still going.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from . import remote

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable

FULL = dict(val_n=300, test_n=None, rounds=20, train_seconds=1200, max_steps=None, final_seconds=7200,
            prompt_train=50, prompt_dev=50, prompt_calls=600)
CONTROL = REPO / "runs" / "control.json"  # optional budget switches, see switch()


class SearchStopped(RuntimeError):
    """The search ended before its last run. The driver stops and leaves the VMs for a restart with ``--resume``."""


def switch(name: str, job: str) -> bool:
    """A switch in ``runs/control.json``: true for every job, or a list of job names."""
    try:
        value = json.loads(CONTROL.read_text()).get(name)
    except (OSError, ValueError):
        return False
    return job in value if isinstance(value, list) else bool(value)


def image_only(model: str) -> bool:
    """True for an image encoder without a language model."""
    from encoders.config import ENCODERS

    return model in ENCODERS


REHEARSAL = dict(val_n=40, test_n=40, rounds=3, train_seconds=None, max_steps=30, final_seconds=None,
                 prompt_train=20, prompt_dev=0, prompt_calls=160)


class Job:
    def __init__(self, job: str, model: str, budget: dict, port: int, max_hours: float = 13, resume: bool = False,
                 pool_size: int = 4):
        self.job, self.model, self.budget, self.port, self.max_hours = job, model, budget, port, max_hours
        self.resume, self.pool_size = resume, pool_size
        self.encoder = image_only(model)
        self.trainer, self.scorer = ("encoders.run", "encoders.evaluate") if self.encoder else ("vlm.train_lora", "vlm.evaluate")
        self.vm = job            # the pool member this object talks to
        self.copied: dict[str, int] = {}   # VM -> record files checked in the last copy
        self.side = False        # True for a copy that runs a stage in parallel, see beside()
        self.watch = {job}       # VMs kept alive by this driver
        self.exclude = ""        # tar options for files that ``collect`` leaves on the VM
        self.lock = threading.RLock()
        self.dir = REPO / "runs" / job
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state = {"job": job, "model": model, "stage": "-", "round": None, "last_val_rmse": None,
                      "best_val_rmse": None, "state": "queued", "numbers": {}, "failed_stages": {}}
        if self.encoder:
            self.state.update(kind="image encoder, no language model", framework="Keras 3 on the JAX backend")
        self.t0 = time.time()
        if resume and (self.dir / "state.json").exists():
            self.state = json.loads((self.dir / "state.json").read_text())
            self.t0 -= self.state.get("elapsed_seconds", 0)
        self.save()

    def has(self, key: str) -> bool:
        return self.resume and self.got(key)

    def got(self, key: str) -> bool:
        return self.state["numbers"].get(key) is not None

    def save(self, **updates):
        with self.lock:
            if self.side:   # reports under its VM's name
                if "stage" in updates:
                    self.state.setdefault("beside", {})[self.vm] = updates["stage"]
                updates = {k: v for k, v in updates.items()
                           if k not in ("stage", "round", "state", "note", "last_val_rmse", "best_val_rmse")}
            self.state.update(updates)
            self.state["elapsed_seconds"] = round(time.time() - self.t0)
            (self.dir / "state.json").write_text(json.dumps(self.state, indent=1))

    def number(self, key: str, value):
        with self.lock:
            self.state["numbers"][key] = value
            self.save()

    def beside(self, name: str, vm: str, fn) -> threading.Thread:
        """Run one stage on ``vm`` in a thread. The VM is reserved meanwhile."""
        side = copy.copy(self)   # same state and lock
        side.vm, side.side, side.port = vm, True, self.port + 20 + len(self.watch)
        self.watch.add(vm)
        mark = self.dir / "reserved" / vm
        mark.parent.mkdir(exist_ok=True)
        mark.write_text(str(os.getpid()))

        def work():
            try:
                side.attempt(name, lambda: fn(side))
            finally:
                mark.unlink(missing_ok=True)
                with self.lock:
                    self.state.get("beside", {}).pop(vm, None)
                    self.save()

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        return thread

    # remote helpers
    def ssh(self, command: str, check: bool = True, timeout: float | None = None) -> str:
        proc = subprocess.run([str(REPO / "cloud" / "ssh.sh"), self.vm, command], capture_output=True,
                              text=True, timeout=timeout)
        if check and proc.returncode != 0:
            raise RuntimeError(f"remote command failed: {command[:200]}\n{proc.stdout[-1500:]}\n{proc.stderr[-800:]}")
        return proc.stdout

    def keep_alive(self, stop: threading.Event):
        while not stop.wait(180):
            for vm in list(self.watch):
                try:
                    subprocess.run([str(REPO / "cloud" / "ssh.sh"), vm, "true"], capture_output=True, timeout=120)
                except subprocess.TimeoutExpired:
                    pass

    def attempt(self, name: str, fn) -> bool:
        """Run one step. A failure is recorded and does not stop the job."""
        try:
            fn()
        except SearchStopped:
            raise
        except Exception as exc:
            with self.lock:
                self.state["failed_stages"][name] = str(exc)[-1500:]
                self.save()
            return False
        with self.lock:
            if self.state["failed_stages"].pop(name, None):   # failed earlier, ran now
                self.save()
        return True

    def remote_python(self, args: str, log: str, timeout: float = 6 * 3600) -> str:
        cmd = (f"cd ~/galaxy || exit 9; (while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) > /dev/null 2>&1 & BEAT=$!; "
               f"mkdir -p $(dirname {log}); {remote.python(self.job, args)} > {log} 2>&1; RC=$?; kill $BEAT; "
               f"tail -n 1 {log}; exit $RC")
        return self.ssh(cmd, timeout=timeout).strip().splitlines()[-1]

    def remote_detached(self, args: str, out: str, poll: float = 60):
        """Run a module detached from the ssh session and wait for it."""
        self.ssh(f"cd ~/galaxy && mkdir -p {out} && rm -f {out}/exit && (setsid nohup bash -c '"
                 f"(while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) & BEAT=$!; "
                 f"{remote.python(self.job, args)} > {out}/log.txt 2>&1; echo $? > {out}/exit; kill $BEAT' "
                 f"> /dev/null 2>&1 < /dev/null &); sleep 1")
        while True:
            time.sleep(poll)
            try:
                text = self.ssh(f"cat ~/galaxy/{out}/exit 2>/dev/null || echo running", timeout=120).strip()
            except Exception:
                continue  # dropped connection, the run goes on
            if text and text.splitlines()[-1] != "running":
                code = int(text.splitlines()[-1])
                break
        if code != 0:
            raise RuntimeError(f"exit {code}: " + self.ssh(f"tail -n 15 ~/galaxy/{out}/log.txt", check=False)[-1500:])

    def vm_uptime_hours(self) -> float:
        out = subprocess.run([str(REPO / "cloud" / "status.sh"), "--uptime", self.vm], capture_output=True, text=True)
        return float(out.stdout.strip() or 0.0)

    def vm_limit_hours(self) -> float:
        """The run time after which Google Cloud stops this VM."""
        from .pool import real_name

        out = subprocess.run(["gcloud", "compute", "instances", "list", f"--filter=name=('galaxy-{real_name(self.vm)}')",
                              "--format=value(scheduling.maxRunDuration.seconds)"], capture_output=True, text=True)
        try:
            return float(out.stdout.strip()) / 3600
        except ValueError:
            return self.max_hours

    def fresh_allowance(self, needed_hours: float):
        """Restart the VM if less than ``needed_hours`` of its maximum run time is left."""
        up, limit = self.vm_uptime_hours(), self.vm_limit_hours()
        if up + needed_hours <= limit - 0.25:
            return
        if os.environ.get("GALAXY_POOL_OWN_VMS_ONLY") == "1":   # these jobs may not restart a stopped VM
            raise RuntimeError(f"galaxy-{self.vm} has {limit - up:.1f} h of run time left, {needed_hours:.1f} h needed: "
                               "not restarted in place; a fresh VM is needed")
        self.save(note=f"restarting galaxy-{self.vm} for a fresh run-time allowance (up {up:.1f} h of {limit:g})")
        for tries in range(40):
            if subprocess.run([str(REPO / "cloud" / "restart.sh"), self.vm]).returncode == 0:
                break
            self.save(note=f"VM stopped for a fresh allowance; no GPU capacity to start it again yet, {tries + 1} tries")
            time.sleep(180)
        else:
            raise RuntimeError("the VM could not be started again")
        for _ in range(60):
            if subprocess.run([str(REPO / "cloud" / "ssh.sh"), self.vm, "true"], capture_output=True).returncode == 0:
                break
            time.sleep(10)
        self.number("vm_restarts", (self.state["numbers"].get("vm_restarts") or 0) + 1)
        self.save(note=None)

    def fetch(self, remote: str, local: Path):
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(self.ssh(f"cat ~/galaxy/{remote}"))

    def put(self, text: str, remote: str):
        subprocess.run([str(REPO / "cloud" / "ssh.sh"), self.vm, f"mkdir -p $(dirname ~/galaxy/{remote}) && cat > ~/galaxy/{remote}"],
                       input=text, text=True, check=True, capture_output=True)

    # setup, prompt optimisation, scoring
    def setup(self, launch: bool):
        self.save(stage="setup", state="running")
        if launch:
            for tries in range(40):  # no capacity: try again, after half an hour also in the second region
                cmd = [str(REPO / "cloud" / "launch.sh"), self.job, str(self.max_hours), "20"]
                proc = subprocess.run(cmd + (["fallback"] if tries >= 10 else []), stdout=subprocess.PIPE, text=True)
                print(proc.stdout, flush=True)
                if proc.returncode == 0:
                    break
                if proc.returncode == 3:
                    raise RuntimeError("a VM with this job's name already exists")
                self.save(state="queued", note=f"no GPU capacity yet, {tries + 1} tries")
                time.sleep(180)
            else:
                raise RuntimeError("could not create the VM")
            zone = re.search(r"created \S+ in (\S+)", proc.stdout)
            self.save(state="running", note=None, zone=zone.group(1) if zone else None)
            for _ in range(40):
                if subprocess.run([str(REPO / "cloud" / "ssh.sh"), self.job, "true"], capture_output=True).returncode == 0:
                    break
                time.sleep(10)
        subprocess.run([str(REPO / "cloud" / "push.sh"), self.job], check=True, capture_output=True)
        self.ssh(remote.setup_command(self.job, "jax" if self.encoder else "vlm"), timeout=3600)
        if self.encoder:   # fetch the pretrained weights before any clock runs
            self.ssh("cd ~/galaxy && " + remote.python(self.job, f"-m encoders.run --fetch {self.model}")
                     + " >> ~/setup.log 2>&1", timeout=3600)

    def prompt_stage(self, tag: str, served_name: str, run: str | None, seed_prompt: str | None) -> dict:
        b = self.budget
        out = self.dir / tag
        out.mkdir(parents=True, exist_ok=True)
        from vlm.models import MODELS

        extra = f"--adapter {run}/adapter --config {run}/config.yaml" if run else ""
        max_batch = 8 if MODELS[self.model].params_b >= 3 else 16  # the larger models run out of memory beyond this
        self.ssh(f"cd ~/galaxy && mkdir -p runs/{self.job} && (setsid nohup "
                 + remote.python(self.job, f"-m vlm.serve --model {self.model} --name '{served_name}' --port 8000 "
                                           f"--max-batch {max_batch} {extra}")
                 + f" > runs/{self.job}/serve_{tag}.log 2>&1 < /dev/null &); sleep 1")
        tunnel = subprocess.Popen([str(REPO / "cloud" / "tunnel.sh"), self.vm, str(self.port), "8000"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            base = f"http://127.0.0.1:{self.port}/v1"
            for _ in range(120):
                try:
                    urllib.request.urlopen(base + "/models", timeout=5).read()
                    break
                except Exception:
                    time.sleep(5)
            else:
                raise RuntimeError("model server did not come up")
            cmd = [PY, "-m", "search.prompt_gepa", "--served-name", served_name, "--api-base", base,
                   "--n-train", str(b["prompt_train"]), "--n-dev", str(b["prompt_dev"]), "--val-n", str(b["val_n"]),
                   "--max-metric-calls", str(b["prompt_calls"]), "--out", str(out)]
            if seed_prompt is not None:
                (out / "seed_prompt_in.txt").write_text(seed_prompt)
                cmd += ["--seed-prompt-file", str(out / "seed_prompt_in.txt")]
            env = dict(os.environ, PROPOSER_LOG=str(out / "proposer_log.jsonl"),
                       DSPY_CACHEDIR=str(self.dir / "dspy_cache"))  # no sharing between jobs
            with open(out / "log.txt", "w") as log:
                subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            tunnel.terminate()
            self.ssh("pkill -f 'vlm[.]serve'; sleep 3; true", check=False)
        return json.loads((out / "record.json").read_text())

    def test_score(self, tag: str, run: str | None, prompt_text: str | None, split: str = "test_subset") -> float:
        b = self.budget
        args = f"-m {self.scorer} --model {self.model} --split {split} --out runs/{self.job}/test_{tag}"
        if b["test_n"]:
            args += f" --n {b['test_n']}"
        if run:
            args += f" --run {run}"
        self.save(stage=f"test {tag}")
        there = False
        if self.resume:   # wait for a scoring run that an earlier driver started
            going = (f"pgrep -f '{self.scorer.replace('.', '[.]')}.*--out runs/{self.job}/test_{tag}( |$)' > /dev/null "
                     "&& echo going; true")
            while "going" in self.ssh(going, check=False):
                time.sleep(60)
            there = "yes" in self.ssh(f"test -s ~/galaxy/runs/{self.job}/test_{tag}/record.json && echo yes; true", check=False)
        if not there:
            if prompt_text is not None:
                self.put(prompt_text, f"runs/{self.job}/test_{tag}/prompt.txt")
                args += f" --prompt-file runs/{self.job}/test_{tag}/prompt.txt"
            self.remote_python(args, f"runs/{self.job}/test_{tag}/log.txt")
        self.fetch(f"runs/{self.job}/test_{tag}/record.json", self.dir / f"test_{tag}" / "record.json")
        rec = json.loads((self.dir / f"test_{tag}" / "record.json").read_text())
        self.number(f"{tag}_test_rmse", rec["result"]["rmse"])
        self.number(f"{tag}_test_n", rec["n"])
        self.number(f"{tag}_test_unparsed", rec["result"]["n_missing"])
        self.attempt(f"checks {tag}", lambda: self.test_checks(tag, split))
        return rec["result"]["rmse"]

    def test_checks(self, tag: str, split: str):
        """Compare the score with that of a constant answer."""
        from vlm import data
        from vlm.checks import constant_checks, read_predictions

        local = self.dir / f"test_{tag}" / "predictions.jsonl"
        self.fetch(f"runs/{self.job}/test_{tag}/predictions.jsonl", local)
        sp = data.GalaxySplit(split, n=self.budget["test_n"])
        checks = constant_checks(read_predictions(str(local), sp.ids), sp.targets, sp.votes)
        (self.dir / f"test_{tag}" / "checks.json").write_text(json.dumps(checks, indent=1))
        self.number(f"{tag}_test_checks", {k: round(v, 4) for k, v in checks.items()})

    # stages
    def stage_probe(self):
        """Train the head on the frozen encoder for one run of the search's budget and score it."""
        import yaml

        from encoders.config import probe_config

        b = self.budget
        out = f"runs/{self.job}/linear_probe"
        if not self.got("linear_probe_val_rmse"):
            self.save(stage="linear-probe", state="running")
            there = False
            if self.resume:   # wait for a run that an earlier driver started
                going = f"pgrep -f 'encoders[.]run.*--out {out}( |$)' > /dev/null && echo going; true"
                while "going" in self.ssh(going, check=False):
                    time.sleep(60)
                there = "yes" in self.ssh(f"grep -qs '\"state\": \"done\"' ~/galaxy/{out}/record.json && echo yes; true",
                                          check=False)
            if not there:
                self.put(yaml.safe_dump(probe_config(self.model), sort_keys=False), f"{out}/config.yaml")
                budget = f"--max-steps {b['max_steps']}" if b["max_steps"] else f"--train-seconds {b['train_seconds']}"
                self.remote_detached(f"-m {self.trainer} --config {out}/config.yaml --out {out} {budget} "
                                     f"--val-n {b['val_n']}", out)
            self.fetch(f"{out}/record.json", self.dir / "linear_probe" / "record.json")
            rec = json.loads((self.dir / "linear_probe" / "record.json").read_text())
            self.number("linear_probe_val_rmse", rec["val"]["rmse"])
            self.number("linear_probe_val_checks", rec.get("val_checks"))
            self.number("linear_probe_train_seconds", rec["train_seconds"])
            self.number("linear_probe_images_seen", rec["images_seen"])
            self.number("linear_probe_trainable_params", rec.get("trainable_params"))
            self.number("linear_probe_ids_read", rec.get("ids_read"))
            self.number("linear_probe_note", rec.get("note"))
            self.number("pretrained", rec.get("pretrained"))
            self.number("encoder_params", rec.get("encoder_params"))
            self.save(last_val_rmse=rec["val"]["rmse"])
        if not self.got("linear_probe_test_rmse"):
            self.attempt("test linear_probe", lambda: self.test_score("linear_probe", out, None))

    def probe_complete(self) -> bool:
        return all(self.got(k) for k in ("linear_probe_val_rmse", "linear_probe_test_rmse"))

    def stage_d(self):
        from vlm.prompts import SEED_PROMPT

        while self.side and self.search_pid():   # the VM still trains a round of config_search
            time.sleep(20)
        if not self.got("d_val_rmse"):
            self.save(stage="d", state="running")
            rec = self.prompt_stage("d", f"{self.model}@base", None, None)
            self.number("o_val_rmse", rec["val_before"]["rmse"])
            self.number("o_val_unparsed", rec["val_before"]["n_missing"])
            self.number("d_val_rmse", rec["val_after"]["rmse"])
            self.number("d_val_unparsed", rec["val_after"]["n_missing"])
            self.save(last_val_rmse=rec["val_after"]["rmse"])
        if not self.got("o_test_rmse"):
            self.attempt("test o", lambda: self.test_score("o", None, SEED_PROMPT))
        if not self.got("d_test_rmse"):
            self.attempt("test d", lambda: self.test_score("d", None, (self.dir / "d" / "prompt_optimised.txt").read_text()))

    def d_complete(self) -> bool:
        return all(self.got(k) for k in ("d_val_rmse", "o_test_rmse", "d_test_rmse"))

    def search_pid(self, module: str = "search.config_search") -> int | None:
        listing = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
        for line in listing.splitlines():
            if module in line and f"--job {self.job} " in line:
                return int(line.split()[0])
        return None

    def search_complete(self) -> bool:
        try:
            summary = json.loads((self.dir / "f" / "summary.json").read_text())
        except (OSError, ValueError):
            return False
        return bool(summary.get("complete")) or summary.get("rounds_run", 0) >= self.budget["rounds"]

    def follow_search(self, alive):
        b = self.budget
        while alive():
            time.sleep(20)
            rows = self.candidates()
            done = [r for r in rows if r["state"] == "done"]
            if rows:
                self.save(round=f"{len(rows)}/{b['rounds']}",
                          last_val_rmse=done[-1]["val_rmse"] if done else None,
                          best_val_rmse=min((r["val_rmse"] for r in done), default=None))

    def worker_of(self, row: dict) -> str:
        """The pool member a round ran on. Rounds without a worker ran on the first VM."""
        return row.get("worker", f"galaxy-{self.job}")[len("galaxy-"):]

    def stage_f(self):
        b = self.budget
        fdir = self.dir / "f"
        fdir.mkdir(exist_ok=True)
        if not self.search_complete():
            self.save(stage="f", state="running", round=f"{len(self.candidates())}/{b['rounds']}")
            pid = self.search_pid("search.batch_search")
            if pid:   # started by an earlier driver

                def alive():
                    try:
                        os.kill(pid, 0)
                        return True
                    except OSError:
                        return False

                self.follow_search(alive)
            else:   # also takes over from a config_search
                cmd = [PY, "-m", "search.batch_search", "--job", self.job, "--model", self.model,
                       "--rounds", str(b["rounds"]), "--val-n", str(b["val_n"]), "--pool", str(self.pool_size)]
                cmd += ["--max-steps", str(b["max_steps"])] if b["max_steps"] else ["--train-seconds", str(b["train_seconds"])]
                env = dict(os.environ, PROPOSER_LOG=str(fdir / "proposer_log.jsonl"))
                with open(fdir / "log_generations.txt", "a") as log:
                    proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
                    self.follow_search(lambda: proc.poll() is None)
        rows = self.candidates()
        done = [r for r in rows if r["state"] == "done"]
        if not self.search_complete():   # no winner from an unfinished search
            raise SearchStopped(f"the config search stopped after {len(rows)} of {b['rounds']} runs, see f/log_generations.txt")
        if not done:
            raise RuntimeError("the config search produced no scored run, see f/log_generations.txt")
        best = min(done, key=lambda r: r["val_rmse"])
        self.save(round=f"{len(rows)}/{b['rounds']}", best_val_rmse=best["val_rmse"])
        self.number("f20_val_rmse", best["val_rmse"])
        self.number("f20_route", best["route"])
        self.number("f20_round", best["round"])
        self.number("f_rounds_run", len(rows))
        self.number("f_rounds_text", sum(r["route"] == "text" for r in done))
        self.number("f_rounds_head", sum(r["route"] == "head" for r in done))
        generations = sorted({r.get("generation", r["round"]) for r in rows})
        self.number("f_generation_sizes", [sum(r.get("generation", r["round"]) == g for r in rows) for g in generations])
        self.number("f_workers", sorted({r.get("worker", f"galaxy-{self.job}") for r in rows}))
        b_thread = self.dissolve(best, done)
        run = f"runs/{self.job}/f/round_{best['round']:02d}"
        if not self.got("f20_test_rmse"):
            self.attempt("test f20", lambda: self.test_score("f20", run, None))
        if b["final_seconds"] and not self.got("f_val_rmse"):
            self.attempt("f final", lambda: self.final_run(best, run))
        return b_thread

    def dissolve(self, best: dict, done: list[dict]) -> threading.Thread | None:
        """Keep the VM with the best round for the two-hour run, and for a head winner a second one for stage b. Copy
        the records of the others and delete them."""
        from .pool import Pool

        pool = Pool(self.job, self.pool_size, keep_alive=False)
        members = pool.members()
        home = self.worker_of(best)
        if home not in members:
            raise RuntimeError(f"galaxy-{home}, which holds the best round, is gone")
        idle = [m for m, (_, status) in members.items() if m != home and status == "RUNNING" and not pool.reserved(m)]
        b_vm, tb = None, None
        text_runs = [r for r in done if r["route"] == "text"]
        if best["route"] == "head" and text_runs and not self.got("b_test_rmse") and not switch("skip_b_for_head_winner", self.job):
            tb = min(text_runs, key=lambda r: r["val_rmse"])
            holder = self.worker_of(tb)
            if holder in idle:
                b_vm = holder
            elif holder == home and idle:   # that VM is about to train, so copy the round to another
                b_vm = idle[0]
                self.copy_round(home, b_vm, tb["round"])
        going = [m for m in members if m not in (home, b_vm) and not pool.reserved(m)]
        for m in going:
            self.attempt(f"collect {m}", lambda m=m: self.collect(set(), vm=m))
        # a VM whose copy failed the check is left to power itself off, with its disk
        pool.delete([m for m in going if f"collect {m}" not in self.state["failed_stages"]])
        self.number("f_final_vm", f"galaxy-{home}")
        self.vm = home
        self.watch.clear()
        self.watch.update({home} | ({b_vm} if b_vm else set()) | {m for m in members if pool.reserved(m)})
        if b_vm:
            self.number("b_beside", f"galaxy-{b_vm}")
            return self.beside("b", b_vm, lambda side: side.stage_b(tb))
        return None

    def copy_round(self, src: str, dst: str, round_no: int):
        folder = f"runs/{self.job}/f/round_{round_no:02d}"
        out = subprocess.Popen([str(REPO / "cloud" / "ssh.sh"), src, f"cd ~/galaxy && tar cf - {folder}"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        subprocess.run([str(REPO / "cloud" / "ssh.sh"), dst, "cd ~/galaxy && tar xf -"], stdin=out.stdout, check=True,
                       capture_output=True)
        if out.wait() != 0:
            raise RuntimeError(f"copying round {round_no} from galaxy-{src} to galaxy-{dst} failed")

    def final_run(self, best: dict, run: str):
        b = self.budget
        from vlm.models import MODELS

        self.attempt("collect", lambda: self.collect({best["round"]}))  # a copy before the VM may be restarted
        large = not self.encoder and MODELS[self.model].params_b >= 3
        self.fresh_allowance(b["final_seconds"] / 3600 + (4.0 if large else 2.5))
        self.save(stage="f final", round="final", state="running")
        out = f"runs/{self.job}/f/final"
        self.remote_detached(f"-m {self.trainer} --config {run}/config.yaml --out {out} "
                             f"--train-seconds {b['final_seconds']} --val-n {b['val_n']}", out)
        self.fetch(f"{out}/record.json", self.dir / "f" / "final" / "record.json")
        rec = json.loads((self.dir / "f" / "final" / "record.json").read_text())
        self.number("f_val_rmse", rec["val"]["rmse"])
        self.number("f_route", best["route"])
        self.number("f_train_seconds", rec["train_seconds"])
        self.number("f_images_seen", rec["images_seen"])
        self.number("f_val_checks", rec.get("val_checks"))
        self.number("f_ids_read", rec.get("ids_read"))
        self.save(last_val_rmse=rec["val"]["rmse"])
        self.attempt("test f", lambda: self.test_score("f", out, None))
        if best["route"] == "head":
            if switch("skip_full_test_for_head", self.job):
                self.number("f_full_note", "not scored on the full test split: skipped to stay inside the GPU-hour budget")
            else:
                self.attempt("test f_full", lambda: self.test_score("f_full", out, None, split="test"))

    def stage_b(self, tb: dict | None = None):
        """``tb`` is the text-route round to use when this runs beside the two-hour run of a head winner."""
        from vlm.prompts import PROMPTS

        n = self.state["numbers"]
        if self.got("b_test_rmse") or (tb is None and n.get("b_beside")):
            return
        text_runs = [r for r in self.candidates() if r["state"] == "done" and r["route"] == "text"]
        # the two-hour adapter answers in text
        if tb is None and n.get("f_route") == "text" and n.get("f_val_rmse") is not None:
            winner = next(r for r in self.candidates() if r["round"] == n["f20_round"])
            run, cfg, name = f"runs/{self.job}/f/final", winner["config"], f"{self.model}@final-{winner['candidate']}"
            self.number("b_on", "the two-hour adapter")
        elif tb is None and text_runs and switch("skip_b_for_head_winner", self.job):
            self.number("b_val_rmse", None)
            self.number("b_note", "stage b skipped for a head-route winner to stay inside the GPU-hour budget")
            return
        elif tb is not None or (text_runs and self.worker_of(min(text_runs, key=lambda r: r["val_rmse"])) == self.vm):
            tb = tb or min(text_runs, key=lambda r: r["val_rmse"])
            run, cfg, name = f"runs/{self.job}/f/round_{tb['round']:02d}", tb["config"], f"{self.model}@{tb['candidate']}"
            self.number("b_on", f"the best text-route round of the search (round {tb['round']}, val {tb['val_rmse']:.4f})")
            self.number("b_text_round", tb["round"])
        else:
            self.number("b_val_rmse", None)
            self.number("b_note", "no text-route run in the search" if not text_runs else
                        "the best text-route round was on a VM that had to be deleted before stage b could use it")
            return
        self.fresh_allowance(2.5)
        self.save(stage="b", state="running", round=None)
        rec = self.prompt_stage("b", name, run, PROMPTS.get(cfg["prompt"], cfg["prompt"]))
        self.number("b_val_rmse_before", rec["val_before"]["rmse"])
        self.number("b_val_rmse", rec["val_after"]["rmse"])
        self.number("b_val_unparsed", rec["val_after"]["n_missing"])
        if not self.side:
            self.save(last_val_rmse=rec["val_after"]["rmse"])
        self.attempt("test b", lambda: self.test_score("b", run, (self.dir / "b" / "prompt_optimised.txt").read_text()))

    def run(self, stages: str, launch: bool):
        if not self.resume:
            self.setup(launch)
        for mark in (self.dir / "reserved").glob("*"):   # left by an earlier driver
            try:
                os.kill(int(mark.read_text().strip()), 0)
            except PermissionError:
                pass
            except (OSError, ValueError):
                mark.unlink(missing_ok=True)
        stop = threading.Event()
        threading.Thread(target=self.keep_alive, args=(stop,), daemon=True).start()
        try:
            beside = []
            if "p" in stages and not self.probe_complete():
                if "f" in stages:   # beside the search, on the first VM
                    beside.append(self.beside("linear-probe", self.vm, lambda side: side.stage_probe()))
                else:
                    self.attempt("linear-probe", self.stage_probe)
            if ("o" in stages or "d" in stages) and not self.d_complete():
                if "f" in stages:   # the search uses the rest of the pool meanwhile
                    beside.append(self.beside("d", self.vm, lambda side: side.stage_d()))
                else:
                    self.attempt("d", self.stage_d)
            if "f" in stages:
                self.attempt("f", lambda: beside.append(self.stage_f()))
            for thread in beside:
                if thread is not None:
                    thread.join()
            if "b" in stages:
                self.attempt("b", self.stage_b)
            keep = {self.state["numbers"].get(k) for k in ("f20_round", "b_text_round")} - {None}
            for vm in self.pool_members():
                self.attempt("collect" if vm == self.vm else f"collect {vm}", lambda vm=vm: self.collect(keep, vm=vm))
        finally:
            stop.set()
        self.save(stage="done", state="partial" if self.state["failed_stages"] else "done", round=None)

    def pool_members(self) -> list[str]:
        from .pool import Pool

        pool = Pool(self.job, self.pool_size, keep_alive=False)
        return [m for m in pool.members() if not pool.reserved(m)]

    def all_members(self) -> list[str]:
        from .pool import Pool

        return list(Pool(self.job, self.pool_size, keep_alive=False).members())

    def collect(self, keep_rounds: set[int] | None = None, vm: str | None = None, again: bool = True):
        """Copy the job's files from a VM into ``runs/<job>/vm``, with the weights of ``keep_rounds`` only."""
        vm = vm or self.vm
        skip = self.exclude
        if keep_rounds is not None:
            listed = subprocess.run([str(REPO / "cloud" / "ssh.sh"), vm, f"ls ~/galaxy/runs/{self.job}/f 2>/dev/null; true"],
                                    capture_output=True, text=True).stdout.split()
            for name in listed:
                if name.startswith("round_") and int(name[6:]) not in keep_rounds:
                    skip += f" --exclude='{name}/adapter' --exclude='{name}/head.pt'"
        dest = self.dir / "vm"
        dest.mkdir(exist_ok=True)
        remote = subprocess.Popen([str(REPO / "cloud" / "ssh.sh"), vm,
                                   f"cd ~/galaxy && mkdir -p runs/{self.job} && tar czf - {skip} runs/{self.job} runs/pip_freeze.txt runs/gpu.txt"],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        subprocess.run(["tar", "xzf", "-", "-C", str(dest), "--strip-components=1"], stdin=remote.stdout, check=True)
        if remote.wait() != 0:
            raise RuntimeError(f"copying the job's files from galaxy-{vm} failed")
        # check name and size of every record file, since the VM may be deleted after this
        listed = subprocess.run([str(REPO / "cloud" / "ssh.sh"), vm,
                                 f"cd ~/galaxy/runs/{self.job} && find . -type f \\( -name '*.json' -o -name '*.jsonl' "
                                 "-o -name '*.yaml' -o -name '*.txt' -o -name '*.py' -o -name '*.npy' \\) -not -path '*/adapter/*' "
                                 "-printf '%s %p\\n'"],
                                capture_output=True, text=True)
        if listed.returncode != 0:
            raise RuntimeError(f"could not list the files on galaxy-{vm} to check the copy")
        missing = []
        for line in listed.stdout.splitlines():
            size, _, path = line.partition(" ")
            local = dest / self.job / path
            if not local.is_file() or local.stat().st_size != int(size):
                missing.append(path)
        self.copied[vm] = len(listed.stdout.splitlines())
        if missing and again:   # a file may have been written during the copy
            time.sleep(20)
            return self.collect(keep_rounds, vm, again=False)
        if missing:
            raise RuntimeError(f"the copy of galaxy-{vm} is incomplete: {len(missing)} files differ, e.g. {missing[:3]}")

    def candidates(self) -> list[dict]:
        path = self.dir / "f" / "candidates.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stages", help="default: odfb, or pf for an image encoder without a language model")
    ap.add_argument("--port", type=int, default=8101, help="local port for the tunnel to the model server")
    ap.add_argument("--rehearsal", action="store_true", help="tiny budgets, to test the whole path")
    ap.add_argument("--no-launch", action="store_true", help="the VM already exists")
    ap.add_argument("--keep-vm", action="store_true", help="leave the VM running at the end")
    ap.add_argument("--resume", action="store_true", help="continue a job from its state file")
    ap.add_argument("--max-hours", type=float, default=13, help="the platform stops the first VM after this long")
    ap.add_argument("--pool", type=int, default=4, help="VMs the search may use at the same time, the first one included")
    ap.add_argument("--pixi", action="store_true",
                    help="a new job: every step on its VMs runs as a pixi task from the lock file (remembered for the job)")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z][-a-z0-9]*", a.job):
        ap.error("the job name becomes a VM name: lowercase letters, digits and hyphens only")
    encoder = image_only(a.model)
    a.stages = a.stages or ("pf" if encoder else "odfb")
    if encoder and set(a.stages) - set("pf"):
        ap.error(f"{a.model} is an image encoder without a language model: its stages are p (linear-probe) and f; "
                 "it has no prompt, so o, d and b do not exist for it")
    if not encoder and "p" in a.stages:
        ap.error("stage p (linear-probe) is for image encoders only")
    if a.pixi or encoder:   # Keras and JAX are only in the locked environment
        from vlm.models import MODELS

        remote.mark_pixi(a.job, env=None if encoder else MODELS[a.model].env)
    job = Job(a.job, a.model, REHEARSAL if a.rehearsal else FULL, a.port, a.max_hours, a.resume, a.pool)
    try:
        job.run(a.stages, launch=not a.no_launch)
    except BaseException as exc:
        job.save(state="failed", error=str(exc)[-2000:])
        if a.resume or isinstance(exc, SearchStopped):  # leave the VMs as they are
            raise
        if not a.keep_vm:
            job.ssh("touch /var/run/galaxy/done", check=False)
        raise
    if a.keep_vm:
        return
    for _ in range(360):   # another driver may still use a VM of the pool
        if not list((job.dir / "reserved").glob("*")) or len(job.pool_members()) == len(job.all_members()):
            break
        time.sleep(60)
    members = job.pool_members()
    if job.state["state"] == "done":  # everything is copied, so the VMs, disks and snapshot can go
        from .pool import Pool

        Pool(a.job, a.pool, keep_alive=False).delete(members)   # goes to a job that waits for a VM, else deleted
        subprocess.run([str(REPO / "cloud" / "clone.sh"), "forget", a.job])
        job.save(vm="deleted")
    else:  # powered off within a minute, disks kept
        for vm in members:
            subprocess.run([str(REPO / "cloud" / "ssh.sh"), vm, "touch /var/run/galaxy/done"], capture_output=True)


if __name__ == "__main__":
    main()
