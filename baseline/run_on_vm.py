"""Train and score the DenseNet baseline on its own VM (``galaxy-<job>``).

A smoke run of 60 steps goes through every scoring path first, then comes the real run with a fixed training
time. This driver polls the VM, keeps ``runs/<job>/state.json`` current and copies the results back.

    python -m baseline.run_on_vm --job baseline --train-seconds 24000
"""

from __future__ import annotations

import argparse
import json
import time

from search.run_job import Job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="baseline")
    ap.add_argument("--train-seconds", type=float, default=24000)
    ap.add_argument("--max-hours", type=float, default=10)
    ap.add_argument("--no-launch", action="store_true")
    ap.add_argument("--keep-vm", action="store_true")
    a = ap.parse_args()

    job = Job(a.job, "densenet-2018-port", {}, 0, a.max_hours)
    out = f"runs/{a.job}"
    try:
        job.setup(launch=not a.no_launch)
        job.save(stage="smoke")
        job.remote_python(f"-m baseline.train --out {out}/smoke --max-steps 60 --val-every 30 --val-n 40 "
                          f"--test --test-n 40 --mc-passes 5", f"{out}/smoke/log.txt", timeout=3600)
        job.save(stage="train")
        job.ssh(f"cd ~/galaxy && mkdir -p {out}/main && (setsid nohup bash -c '"
                f"(while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) & BEAT=$!; "
                f"KERAS_BACKEND=torch ~/env/bin/python -m baseline.train --out {out}/main --train-seconds {a.train_seconds} --test "
                f"> {out}/main/log.txt 2>&1; echo $? > {out}/main/exit; kill $BEAT' > /dev/null 2>&1 < /dev/null &); sleep 1")
        while True:
            time.sleep(120)
            try:
                text = job.ssh(f"cd ~/galaxy/{out}/main && (cat exit 2>/dev/null || echo running) && "
                               f"(grep val_rmse train_log.jsonl 2>/dev/null; true) && tail -n 1 log.txt", timeout=120)
            except Exception:
                continue  # a dropped connection, the run on the VM goes on
            lines = text.strip().splitlines()
            curve = [json.loads(line) for line in lines[1:] if line.startswith("{") and "val_rmse" in line and "step" in line
                     and "params" not in line]
            if curve:
                job.save(round=f"pass {len(curve)}", last_val_rmse=curve[-1]["val_rmse"],
                         best_val_rmse=min(c["val_rmse"] for c in curve))
            if lines and lines[0] != "running":
                code = int(lines[0])
                break
        job.collect()
        if code != 0:
            raise RuntimeError(f"baseline training exited with {code}, see vm/{a.job}/main/log.txt")
        rec = json.loads((job.dir / "vm" / a.job / "main" / "record.json").read_text())
        for key in ("val_last", "val_best"):
            job.number(key, rec[key])
        for key in ("test_subset_last", "test_subset_best", "test_best"):
            if key in rec:
                job.number(f"{key}_rmse", rec[key]["rmse"])
                job.number(f"{key}_n", rec[key]["n"])
        job.save(stage="done", state="done")
    except BaseException as exc:
        job.save(state="failed", error=str(exc)[-2000:])
        raise
    finally:
        if not a.keep_vm:
            job.ssh("touch /var/run/galaxy/done", check=False)


if __name__ == "__main__":
    main()
