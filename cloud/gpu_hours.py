"""Read `gcloud compute instances list` CSV rows on stdin, print GPU-hours per VM and for the group.

Hours are counted from VM start times. Every run of a VM (one start to one stop) is kept in a
ledger file under runs/, so VMs that were deleted or restarted still count towards the total.

    ... | python3 gpu_hours.py            table
    ... | python3 gpu_hours.py --total    just the group total, one number
"""
import datetime as dt
import json
import sys
from pathlib import Path

LEDGER = Path(__file__).resolve().parent.parent / "runs" / "gpu_ledger.json"

now = dt.datetime.now(dt.timezone.utc)
ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
live = {}
for line in sys.stdin:
    name, zone, status, start, stop, ip = (line.rstrip("\n").split(",") + [""] * 6)[:6]
    if not start:
        live[name] = (zone, status, ip, None)
        continue
    t0 = dt.datetime.fromisoformat(start)
    stopped = status in ("TERMINATED", "STOPPED", "SUSPENDED") and stop and dt.datetime.fromisoformat(stop) > t0
    key = f"{name}|{start}"
    ledger[key] = {"vm": name, "start": start, "stop": stop if stopped else None, "seen": now.isoformat()}
    live[name] = (zone, status, ip, key)


def hours(run: dict) -> float:
    end = run["stop"] or (now.isoformat() if run["vm"] in live and live[run["vm"]][3] == f"{run['vm']}|{run['start']}"
                          else run["seen"])
    return max(0.0, (dt.datetime.fromisoformat(end) - dt.datetime.fromisoformat(run["start"])).total_seconds() / 3600)


LEDGER.parent.mkdir(exist_ok=True)
LEDGER.write_text(json.dumps(ledger, indent=1))
per_vm = {}
for run in ledger.values():
    per_vm[run["vm"]] = per_vm.get(run["vm"], 0.0) + hours(run)
total = sum(per_vm.values())
if "--total" in sys.argv:
    print(f"{total:.2f}")
    sys.exit(0)
print(f"{'vm':28s} {'zone':15s} {'state':11s} {'gpu_hours':>9s}  ip")
for name in sorted(per_vm):
    zone, status, ip, _ = live.get(name, ("-", "deleted", "", None))
    print(f"{name:28s} {zone:15s} {status:11s} {per_vm[name]:9.2f}  {ip}")
for name in sorted(set(live) - set(per_vm)):
    print(f"{name:28s} {live[name][0]:15s} {live[name][1]:11s} {0.0:9.2f}  {live[name][2]}")
print(f"group total: {total:.2f} GPU-hours")
