"""The pool of VMs that one job's search runs on.

``galaxy-<job>`` is the first VM. The others (``galaxy-<job>-w2`` ...) are cloned from a snapshot of its disk. The pool
leaves a VM alone while the process whose id is in ``runs/<job>/reserved/<vm>`` is alive.

Jobs can pass VMs to each other. A pool that finds no GPU in any zone puts a request into ``runs/waiting``. A pool that
lets a VM go wipes it, answers in ``runs/handover`` and records the new job in ``runs/owners/<vm>``. Without a request
the VM is deleted. ``runs/<job>/f/pool.jsonl`` logs all of this.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CLOUD = REPO / "cloud"
WAITING, HANDOVER, OWNERS = REPO / "runs" / "waiting", REPO / "runs" / "handover", REPO / "runs" / "owners"
# stops a job's processes and removes its run folders, keeping the dataset, the environment and the weights cache
WIPE = ("pkill -u \"$USER\" -f '[p]ython.* -m (vlm|cnn|baseline|search)\\.' ; sleep 3; "
        "pkill -9 -u \"$USER\" -f '[p]ython.* -m (vlm|cnn|baseline|search)\\.' ; "
        "mkdir -p ~/galaxy/runs ; find ~/galaxy/runs -mindepth 1 -maxdepth 1 ! -name pip_freeze.txt ! -name gpu.txt "
        "-exec rm -rf {} + ; rm -rf /tmp/galaxy* ; rm -f /var/run/galaxy/done ; "
        "touch /var/run/galaxy/heartbeat ; sleep 2 ; "
        "echo LEFT=$(ls -A ~/galaxy/runs | grep -v -x -e pip_freeze.txt -e gpu.txt | wc -l) GPU_MIB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)")


RETRY_SECONDS = 600   # wait after every zone refused, for a pool that uses its own VMs only
FIRST = REPO / "runs" / "first_vm"   # <job>: name of the reused VM that serves as its first VM


def real_name(vm: str) -> str:
    """Cloud name of a job's first VM, without ``galaxy-``."""
    try:
        return (FIRST / vm).read_text().split()[0]
    except (OSError, IndexError):
        return vm


def group_vms() -> dict[str, tuple[str, str]]:
    """``{name: (zone, status)}`` of all VMs of the experiment."""
    out = subprocess.run(["gcloud", "compute", "instances", "list", "--filter=labels.group=galaxy-vlm",
                          "--format=csv[no-heading](name,zone.basename(),status)"], capture_output=True, text=True).stdout
    vms = {}
    for line in out.splitlines():
        name, zone, status = (line.split(",") + ["", ""])[:3]
        if name.startswith("galaxy-"):
            vms[name[7:]] = (zone, status)
    if FIRST.exists():
        for given in FIRST.iterdir():   # listed under the job it now serves
            real = real_name(given.name)
            if real != given.name and real in vms:
                vms[given.name] = vms.pop(real)
    return vms


def owner_of(vm: str) -> str | None:
    """The job a VM was passed to, else None."""
    try:
        return (OWNERS / vm).read_text().strip() or None
    except OSError:
        return None


def hours_left(vm: str) -> float:
    """Hours until the platform stops the VM."""
    out = subprocess.run(["gcloud", "compute", "instances", "list", f"--filter=name=('galaxy-{real_name(vm)}')",
                          "--format=value(scheduling.maxRunDuration.seconds,lastStartTimestamp)"],
                         capture_output=True, text=True).stdout.split()
    try:
        from datetime import datetime

        up = time.time() - datetime.fromisoformat(out[1]).timestamp()
        return (float(out[0]) - up) / 3600
    except (IndexError, ValueError):
        return 0.0


def reachable(vm: str, timeout: float = 45) -> bool:
    try:
        return subprocess.run([str(CLOUD / "ssh.sh"), vm, "true"], capture_output=True, timeout=timeout).returncode == 0
    except subprocess.TimeoutExpired:
        return False


class Pool:
    def __init__(self, job: str, size: int = 4, max_hours: float = 12, wait: float = 600, keep_alive: bool = True,
                 need_hours: float = 4.0, prepare: str | None = None):
        """``need_hours``: run time that a VM from another job must have left.
        ``prepare``: shell command run once on such a VM.
        """
        self.job, self.size, self.max_hours, self.wait = job, size, max_hours, wait
        self.need_hours, self.prepare = need_hours, prepare
        # GALAXY_POOL_OWN_VMS_ONLY=1: never take a VM from another job or pass one on
        self.own_only = os.environ.get("GALAXY_POOL_OWN_VMS_ONLY") == "1"
        self.dir = REPO / "runs" / job
        (self.dir / "f").mkdir(parents=True, exist_ok=True)
        (self.dir / "reserved").mkdir(exist_ok=True)
        for folder in (WAITING, HANDOVER, OWNERS):
            folder.mkdir(parents=True, exist_ok=True)
        self.own_names = [job] + [f"{job}-w{n}" for n in range(2, size + 1)]
        self.making: dict[str, threading.Thread] = {}
        self.not_waited_for: set[str] = set()   # took longer than ``wait`` to come up
        self.refused: set[str] = set()          # found no GPU in any zone
        self.snapshot_lock = threading.Lock()
        self.closed = threading.Event()
        self.not_kept_alive: set[str] = set()   # finished members, left to power off when idle
        if keep_alive:
            threading.Thread(target=self._keep_alive, daemon=True).start()

    def log(self, **row):
        with open(self.dir / "f" / "pool.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")

    # members
    def taken_over(self) -> dict[str, dict]:
        """``{vm: {"from_job": ..., "instead_of": ...}}`` for the VMs from other jobs."""
        try:
            return json.loads((self.dir / "taken_over.json").read_text())
        except (OSError, ValueError):
            return {}

    def reused_from(self, vm: str) -> str | None:
        return self.taken_over().get(vm, {}).get("from_job")

    @property
    def names(self) -> list[str]:
        """Own VMs that were not passed on, and those received."""
        mine = [n for n in self.own_names if owner_of(n) in (None, self.job)]
        return mine + [n for n in self.taken_over() if n not in mine and owner_of(n) == self.job]

    def members(self) -> dict[str, tuple[str, str]]:
        vms = group_vms()
        return {n: vms[n] for n in self.names if n in vms}

    def reserved(self, vm: str) -> bool:
        path = self.dir / "reserved" / vm
        try:
            os.kill(int(path.read_text().strip()), 0)
        except PermissionError:
            pass   # the process of another user
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            return False
        return True

    def free(self) -> list[str]:
        """Running members that answer and are neither reserved nor still being set up."""
        out = []
        for name, (_, status) in self.members().items():
            busy = name in self.making and self.making[name].is_alive()
            if status == "RUNNING" and not busy and not self.reserved(name) and reachable(name):
                out.append(name)
        return out

    def _keep_alive(self):
        while not self.closed.wait(170):
            for name, (_, status) in self.members().items():
                if status == "RUNNING" and name not in self.not_kept_alive:
                    reachable(name)   # a connection refreshes the VM's heartbeat

    def stop_keep_alive(self, vm: str) -> None:
        """Let ``vm`` power itself off once it is idle (cloud/startup.sh)."""
        self.not_kept_alive.add(vm)

    # growing
    def snapshot(self) -> bool:
        with self.snapshot_lock:
            return subprocess.run([str(CLOUD / "clone.sh"), "snapshot", self.job], capture_output=True).returncode == 0

    def _make(self, name: str, existing: bool):
        start = time.time()
        tries = 0
        if existing and self.own_only:   # make a stopped worker again from the snapshot
            if name == self.job:           # holds the job's files, so leave it alone
                if not getattr(self, "first_left", False):
                    self.first_left = True
                    self.log(event="first VM stopped, not started in place", worker=f"galaxy-{name}")
                return
            subprocess.run([str(CLOUD / "stop.sh"), "delete", name], capture_output=True)
            self.log(event="stopped worker deleted, to be made again", worker=f"galaxy-{name}")
            existing = False
        while not self.closed.is_set():
            tries += 1
            if existing:   # powered-off member
                proc = subprocess.run(["gcloud", "compute", "instances", "start", f"galaxy-{name}", "--zone",
                                       self.members().get(name, ("", ""))[0], "--quiet"], capture_output=True, text=True)
            else:
                if not self.snapshot():   # nothing to clone yet, so a VM from another job will do
                    if self.own_only:
                        self.closed.wait(120)
                        continue
                    given = self._wait_for_handover(name, 120)
                    if given:
                        self._take_over(name, given, start, tries)
                        return
                    continue
                proc = subprocess.run([str(CLOUD / "clone.sh"), "worker", self.job, name.rsplit("-w", 1)[1],
                                       str(self.max_hours)], capture_output=True, text=True)
            if proc.returncode in (0, 3):
                break
            self.refused.add(name)   # take() does not wait for this one
            if self.own_only:
                self.log(event="every zone refused", worker=f"galaxy-{name}", tries=tries)
                self.closed.wait(RETRY_SECONDS)
            given = None if existing or self.own_only else self._wait_for_handover(name, 180)
            self.refused.discard(name)
            if given:
                self._take_over(name, given, start, tries)
                return
            if existing:
                time.sleep(180)
        else:
            return
        for _ in range(60):
            if reachable(name, 30):
                break
            time.sleep(10)
        if not existing:   # the snapshot also holds the run files of the first VM
            subprocess.run([str(CLOUD / "ssh.sh"), name, f"rm -rf ~/galaxy/runs/{self.job}"], capture_output=True)
        subprocess.run([str(CLOUD / "push.sh"), name], capture_output=True)
        zone = re.search(r"created \S+ in (\S+)", proc.stdout)
        self.log(event="restarted" if existing else "created", worker=f"galaxy-{name}",
                 zone=zone.group(1) if zone else self.members().get(name, ("?", ""))[0],
                 tries=tries, seconds_to_ready=round(time.time() - start))

    def _wait_for_handover(self, name: str, seconds: float) -> dict | None:
        """Ask other pools for a VM and wait for an answer."""
        ask, answer = WAITING / f"{self.job}__{name}.json", HANDOVER / f"{self.job}__{name}.json"
        claimed = ask.with_suffix(".claimed")
        claimed.unlink(missing_ok=True)
        ask.write_text(json.dumps({"job": self.job, "name": name, "hours": self.need_hours, "pid": os.getpid()}))
        end = time.time() + seconds
        while time.time() < end and not self.closed.is_set() and not answer.exists():
            time.sleep(5)
        try:
            ask.unlink()
        except FileNotFoundError:   # someone did and is wiping the VM
            for _ in range(120):
                if answer.exists() or not claimed.exists():
                    break
                time.sleep(5)
            time.sleep(2)
        if not answer.exists():
            return None
        given = json.loads(answer.read_text())
        answer.unlink()
        return given

    def _take_over(self, name: str, given: dict, start: float, tries: int):
        """Add a VM from another job, under its old name."""
        vm, t0 = given["vm"], time.time()
        book = self.taken_over()
        book[vm] = {"from_job": given["from_job"], "instead_of": name}
        (self.dir / "taken_over.json").write_text(json.dumps(book, indent=1))
        subprocess.run([str(CLOUD / "ssh.sh"), vm, WIPE], capture_output=True)   # wiped a second time
        subprocess.run([str(CLOUD / "push.sh"), vm], capture_output=True)
        prepared = None
        if self.prepare:
            t1 = time.time()
            proc = subprocess.run([str(CLOUD / "ssh.sh"), vm, self.prepare], capture_output=True, text=True)
            prepared = {"seconds": round(time.time() - t1), "ok": proc.returncode == 0,
                        "said": (proc.stdout + proc.stderr)[-300:]}
        self.log(event="taken over", worker=f"galaxy-{vm}", reused=True, from_job=given["from_job"],
                 instead_of=f"galaxy-{name}", zone=given.get("zone"), hours_left=given.get("hours_left"),
                 wipe=given.get("wipe"), seconds_wiping=given.get("seconds_wiping"),
                 seconds_to_ready=round(time.time() - t0), prepare=prepared,
                 tries_to_create_first=tries, seconds_waiting_before=round(t0 - start))

    def grow(self, total: int):
        """Start workers until ``total`` VMs run, reserved ones included."""
        have = self.members()
        for name in self.names:
            running = sum(1 for n in self.names if (n in have and have[n][1] == "RUNNING") or
                          (n in self.making and self.making[n].is_alive()))
            if running >= min(total, self.size):
                return
            busy = name in self.making and self.making[name].is_alive()
            if busy or (name in have and have[name][1] not in ("TERMINATED", "STOPPED")):
                continue
            if name == self.job and name not in have:
                continue   # the job driver creates the first VM
            self.making[name] = threading.Thread(target=self._make, args=(name, name in have), daemon=True)
            self.making[name].start()

    def take(self, want: int) -> list[str]:
        """``want`` workers, or fewer if the rest need more than ``self.wait`` seconds. They join a later generation."""
        reserved = sum(self.reserved(n) for n in self.members())
        self.grow(want + reserved)
        first_ready = None
        while True:
            free = self.free()
            if len(free) >= want:
                return free[:want]
            coming = [n for n, t in self.making.items()
                      if t.is_alive() and n not in self.not_waited_for and n not in self.refused]
            if free:
                first_ready = first_ready or time.time()
                if not coming or time.time() - first_ready > self.wait:
                    self.not_waited_for.update(coming)
                    return free
            time.sleep(15)

    def offer(self, vm: str) -> str | None:
        """Pass a VM to a waiting job. Returns that job, or None if no request fits."""
        zone, status = group_vms().get(vm, ("", ""))
        if status != "RUNNING":
            return None
        left = None
        for ask in sorted(WAITING.glob("*.json"), key=lambda f: f.stat().st_mtime if f.exists() else 0):
            try:
                want = json.loads(ask.read_text())
            except (OSError, ValueError):
                continue
            if want["job"] == self.job or time.time() - ask.stat().st_mtime > 300:
                continue
            try:
                os.kill(int(want.get("pid", 0)), 0)
            except PermissionError:
                pass
            except (OSError, ValueError):
                continue   # the asking process has ended
            left = hours_left(vm) if left is None else left
            if left - 0.25 < float(want.get("hours", 4)):
                continue   # too little run time left
            claimed = ask.with_suffix(".claimed")
            try:
                os.rename(ask, claimed)
            except OSError:
                continue
            t0 = time.time()
            proc = subprocess.run([str(CLOUD / "ssh.sh"), vm, WIPE], capture_output=True, text=True)
            wipe = (re.search(r"LEFT=\S* GPU_MIB=\S*", proc.stdout) or [""])[0] if proc.stdout else ""
            if not wipe.startswith("LEFT=0 "):   # not clean, so nobody gets it
                claimed.unlink(missing_ok=True)
                self.log(event="hand-over refused", worker=f"galaxy-{vm}", why=f"wipe said {wipe or proc.stderr[-200:]!r}")
                return None
            (OWNERS / vm).write_text(want["job"])
            book = self.taken_over()
            if book.pop(vm, None) is not None:
                (self.dir / "taken_over.json").write_text(json.dumps(book, indent=1))
            subprocess.run(["gcloud", "compute", "instances", "add-labels", f"galaxy-{real_name(vm)}", "--zone", zone,
                            f"--labels=job={want['job']}-reused"], capture_output=True)
            answer = HANDOVER / ask.name
            answer.with_suffix(".tmp").write_text(json.dumps({
                "vm": vm, "from_job": self.job, "zone": zone, "hours_left": round(left, 2), "wipe": wipe,
                "seconds_wiping": round(time.time() - t0)}))
            os.rename(answer.with_suffix(".tmp"), answer)
            claimed.unlink(missing_ok=True)
            return want["job"]
        return None

    def delete(self, vms: list[str]):
        """Pass members on or delete them. Copy their files first."""
        def let_go(vm):
            taker = None if self.own_only else self.offer(vm)
            if taker:
                self.log(event="handed over", worker=f"galaxy-{vm}", to_job=taker)
                return
            subprocess.run([str(CLOUD / "stop.sh"), "delete", vm], capture_output=True)
            (OWNERS / vm).unlink(missing_ok=True)
            book = self.taken_over()
            if book.pop(vm, None) is not None:
                (self.dir / "taken_over.json").write_text(json.dumps(book, indent=1))
            self.log(event="deleted", worker=f"galaxy-{vm}")

        threads = [threading.Thread(target=let_go, args=(vm,)) for vm in vms]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def close(self):
        self.closed.set()
