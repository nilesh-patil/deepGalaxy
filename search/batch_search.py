"""The config search, in generations of candidates trained side by side on a pool of VMs.

    python -m search.batch_search --job qwen35-08b --model qwen3.5-0.8b --rounds 20 --train-seconds 1200 --val-n 300
    python -m search.batch_search --job enc-siglip2 --model siglip2-base --rounds 20 --train-seconds 1200 --val-n 300

For each generation the proposer sees all results so far and writes one config per free VM. Every config trains for the
same wall-clock time on its own GPU. The best of a generation becomes the incumbent if it beats the lowest validation
RMSE so far. ``--rounds`` counts every run, including failed ones and those already made one at a time by
``search.config_search``.

Rows go to ``runs/<job>/f/candidates.jsonl``. ``seen`` in a row lists the candidates whose results the proposer had.
Image encoders (``encoders/``) use the same loop with their own config rules, prompt text and trainer. An interrupted
loop can be started again and continues its generation.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

from encoders import config as encoder_config
from vlm import config as cfgmod

from .config_search import BACKGROUND, OBJECTIVE, SEEDS, candidate_hash, config_diff, remote_run_factory, synthetic_run
from . import remote
from .pool import Pool
from .propose import ask, through_dspy
from .reflect import GIVEN, generation_setting

REPO = Path(__file__).resolve().parent.parent

ASK = """\
Write exactly {k} new configs. They are trained at the same time on {k} identical GPUs and none of them
sees the others' results, so spend them on {k} different directions (different ideas about what limits
the score), not on small variations of one idea. None may repeat a config from the list of runs.
{left} runs are left in total after these, so later generations can follow up on whatever works.

Reply with {k} sections and nothing else, each of the form

### Candidate <n>: <one line: the idea this config tests>
```yaml
<the complete config>
```
"""


def task_for(job: str, model: str) -> SimpleNamespace:
    """Config rules, starting config, prompt texts and trainer of a model, and the command that readies a reused VM."""
    if model in encoder_config.ENCODERS:   # Keras on JAX, weights from KerasHub
        fetch = f"{remote.setup_command(job, 'jax')} ; cd ~/galaxy && " + remote.python(job, f"-m encoders.run --fetch {model}")
        return SimpleNamespace(encoder=True, config=encoder_config, seed=dict(encoder_config.SEEDS.get(model, {})),
                               objective=encoder_config.OBJECTIVE, background=encoder_config.background(model),
                               module="encoders.run", fetch=fetch)
    get = ("-c \"from huggingface_hub import snapshot_download; from vlm.models import MODELS; "
           f"s = MODELS['{model}']; snapshot_download(s.repo, revision=s.revision)\"")
    if remote.uses_pixi(job):   # the VM may come from a job without the lock, so install it first
        fetch = f"{remote.setup_command(job, 'vlm')} ; cd ~/galaxy && {remote.PIXI} -e {remote.vlm_env(job)} python {get}"
    else:
        fetch = f"cd ~/galaxy && ~/env/bin/python {get}"
    return SimpleNamespace(encoder=False, config=cfgmod, seed=dict(SEEDS.get(model, {})), objective=OBJECTIVE,
                           background=BACKGROUND, module="vlm.train_lora", fetch=fetch)


# fields of an image-encoder record that are copied into its row
ENCODER_FIELDS = ("pretrained", "input_px", "framework", "backend", "versions", "params_total", "trainable_params",
                  "encoder_training", "stage_label", "seconds_to_first_step", "jit_inside_budget", "images_per_second",
                  "peak_gpu_gb_in_use", "ids_read")


class NoPool:
    """A pool without VMs, for ``--synthetic``."""

    def __init__(self, size: int):
        self.size = size

    def take(self, want: int) -> list[str]:
        return [f"synthetic-{i + 1}" for i in range(min(want, self.size))]

    def reused_from(self, vm: str):
        return None

    def close(self):
        pass


def one_at_a_time_pid(job: str) -> int | None:
    listing = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    for line in listing.splitlines():
        if "search.config_search" in line and f"--job {job} " in line:
            return int(line.split()[0])
    return None


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def history_text(rows: list[dict]) -> str:
    lines = []
    for r in rows:
        what = json.dumps(r.get("diff_vs_seed") or {}) if r.get("config") else "(invalid config)"
        if r["state"] == "done":
            worst = sorted((r.get("rmse_per_question") or {}).items(), key=lambda kv: -kv[1])[:3]
            verdict = (f"RMSE {r['val_rmse']:.4f} ({'kept' if r['accepted'] else 'rejected'}), {r.get('steps')} steps, "
                       f"{r.get('images_seen')} images, peak GPU memory {r.get('peak_gpu_gb')} GB of 22.5, "
                       f"{r.get('n_missing')} unparsed answer cells, worst questions "
                       + ", ".join(f"{q} {v:.3f}" for q, v in worst))
        else:
            verdict = "FAILED: " + (r.get("error") or "")[-300:].replace("\n", " ")
        lines.append(f"run {r['round']}: changes vs first config {what} -> {verdict}")
    return "All runs so far (each line: changes against the first config -> result):\n" + "\n".join(lines)


def parse_reply(reply: str) -> list[tuple[str, str]]:
    found = re.findall(r"###\s*Candidate\s*\d+\s*:\s*([^\n]*)\n+```(?:yaml|yml)?\n(.*?)```", reply, flags=re.S)
    return [(text.strip() + "\n", reason.strip()) for reason, text in found]


def propose(k: int, rows: list[dict], best: dict | None, left: int, job: str = "", first: dict | None = None,
            task: SimpleNamespace | None = None) -> list[tuple[str, str]]:
    """Up to ``k`` new configs, each with a one-line reason.

    As long as no run has scored (``best`` is None) the proposer sees the first config and the errors.
    """
    background = (task.background if task else BACKGROUND).rsplit("Reply with", 1)[0].rstrip()
    objective = task.objective if task else OBJECTIVE
    if best:
        shown = (f"The best config so far (run {best['round']}, validation RMSE {best['val_rmse']:.4f}):\n"
                 f"```yaml\n{yaml.safe_dump(best['config'], sort_keys=False)}```")
    else:
        shown = ("No run has produced a score yet; the list of runs says how each one failed. The first config:\n"
                 f"```yaml\n{yaml.safe_dump(first, sort_keys=False)}```")
    base = f"{objective}\n\n{background}\n\n{shown}\n\n{history_text(rows)}\n\n"
    tried = {r["candidate"] for r in rows}
    out: list[tuple[str, str]] = []
    for attempt in range(2):
        need = k - len(out)
        note = ""
        if attempt:
            note = (f"\nYour last reply gave {len(out)} usable new configs. Write {need} more, different from these and "
                    "from every run above:\n" + "\n".join(f"- {reason}\n```yaml\n{text}```" for text, reason in out) + "\n")
        for text, reason in parse_reply(ask(job, base + note + ASK.format(k=need, left=left), timeout=900)):
            h = candidate_hash(text)
            if h not in tried and len(out) < k:
                tried.add(h)
                out.append((text, reason))
        if len(out) == k:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="job name; the first VM is galaxy-<job>")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rounds", type=int, default=20, help="training runs in total, runs made one at a time included")
    ap.add_argument("--train-seconds", type=float, default=1200)
    ap.add_argument("--max-steps", type=int, help="smoke tests only: fixed step count instead of wall-clock")
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--pool", type=int, default=4, help="VMs at most, the first one included")
    ap.add_argument("--max-hours", type=float, default=12, help="the platform stops a new worker after this long")
    ap.add_argument("--synthetic", action="store_true", help="made-up scores and no VMs, for testing the loop")
    a = ap.parse_args()

    out = REPO / "runs" / a.job / "f"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "candidates.jsonl"
    if a.model in encoder_config.ENCODERS and not a.synthetic and not remote.uses_pixi(a.job):
        ap.error("an image-encoder job runs from the lock file (pixi environment jax): start it with search.run_job")
    task = task_for(a.job, a.model)
    seed_cfg = task.config.validate(dict(task.seed, model=a.model))
    seed_text = yaml.safe_dump(seed_cfg, sort_keys=False)
    # a VM taken over from another job first fetches this job's model
    pool = NoPool(a.pool) if a.synthetic else Pool(a.job, a.pool, a.max_hours, prepare=task.fetch)

    def log(**row):
        row["proposal_step"] = "dspy predictor" if through_dspy(a.job) else "command"
        with open(out / "generations.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")

    # let a search that runs one config at a time finish its current run, then take over
    old = None if a.synthetic else one_at_a_time_pid(a.job)
    if old:
        (out / "gepa").mkdir(exist_ok=True)
        (out / "gepa" / "gepa.stop").touch()
        threading.Thread(target=pool.snapshot, daemon=True).start()
        rows = read_rows(path)
        times = [r["eval_seconds"] for r in rows if r.get("state") == "done"]
        if rows and times:   # grow the pool shortly before that run ends
            ends = path.stat().st_mtime + 90 + sum(times) / len(times)
            while one_at_a_time_pid(a.job) and time.time() < ends - 420:
                time.sleep(15)
        left = a.rounds - len(rows) - 1
        if left > 0:
            pool.grow(min(a.pool, left) + sum(pool.reserved(n) for n in pool.members()))
        while one_at_a_time_pid(a.job):
            time.sleep(10)
    if (out / "summary.json").exists():
        (out / "summary.json").rename(out / "summary_one_at_a_time.json")

    rows = read_rows(path)
    generation = max((r.get("generation", r["round"]) for r in rows), default=0)
    while len(rows) < a.rounds:
        generation += 1
        done = [r for r in rows if r["state"] == "done"]
        best = min(done, key=lambda r: r["val_rmse"]) if done else None
        want = 1 if best is None else min(a.pool, a.rounds - len(rows))   # one at a time until something has scored
        started = time.time()
        gen_dir = out / f"generation_{generation:02d}"
        gen_dir.mkdir(exist_ok=True)
        plan, placed = gen_dir / "candidates.json", gen_dir / "workers.json"
        adopt = plan.exists()   # restarted in the middle of a generation
        if adopt and placed.exists():   # its runs were already placed, so stay on those workers
            workers = json.loads(placed.read_text())
            while not a.synthetic:
                gone = [w for w in workers if pool.members().get(w, ("", ""))[1] != "RUNNING"]
                spare = [w for w in pool.free() if w not in workers] if gone else []
                for w, new in zip(list(gone), spare):
                    workers[workers.index(w)] = new
                if len(spare) >= len(gone):
                    break
                time.sleep(60)
            pool.grow(min(a.pool, a.rounds - len(rows)) + sum(pool.reserved(n) for n in pool.members()))
        else:
            workers = pool.take(want)
        waited = round(time.time() - started)
        setting = GIVEN if not rows and not adopt else generation_setting(gen_dir, adopt)
        if adopt:
            cands = [tuple(c) for c in json.loads(plan.read_text())][:len(workers)]
        elif not rows:
            cands = [(seed_text, "the starting config")]
        else:   # even if every run so far failed: the proposer sees the errors
            cands = propose(len(workers), rows, best, a.rounds - len(rows) - len(workers), a.job, first=seed_cfg, task=task)
        plan.write_text(json.dumps(cands, indent=1))
        workers = workers[:len(cands)]
        placed.write_text(json.dumps(workers))
        proposer_seconds = round(time.time() - started - waited)
        seen = [r["candidate"] for r in rows]
        new_rows: list[dict | None] = [None] * len(cands)

        def run_slot(slot: int):
            text, reason = cands[slot]
            worker, round_no = workers[slot], len(rows) + slot + 1
            saved = gen_dir / f"slot_{slot + 1}.json"
            if saved.exists():
                new_rows[slot] = json.loads(saved.read_text())
                return
            row = {"round": round_no, "generation": generation, "slot": slot + 1, "generation_size": len(cands),
                   "worker": f"galaxy-{worker}", "worker_reused_from": pool.reused_from(worker), "seen": seen, "candidate": candidate_hash(text),
                   "parent": best["candidate"] if best else None, "reason": reason,
                   "proposer_setting": GIVEN if reason == "the starting config" else setting}
            note = gen_dir / f"slot_{slot + 1}_note.txt"   # hand-written reason why a slot was run again,
            if note.exists():                               # when the config was not at fault
                row["infrastructure_note"] = note.read_text().strip()
            start = time.time()
            try:
                cfg = task.config.parse(text)
                if cfg["model"] != seed_cfg["model"]:
                    raise ValueError("the model may not be changed")
                row.update(config=cfg, diff_vs_seed=config_diff(seed_cfg, cfg),
                           diff_vs_parent=config_diff(best["config"], cfg) if best else {}, seed=cfg["seed"])
                run = synthetic_run if a.synthetic else remote_run_factory(
                    a.job, f"runs/{a.job}/f", a.train_seconds, a.val_n, a.max_steps, vm=worker, module=task.module)
                try:
                    rec = run(cfg, round_no, adopt)
                except Exception as exc:
                    if "TRAIN-FAILED" in str(exc):
                        raise
                    row["connection_retries"] = 1   # a lost connection is no fault of the config, so try once more
                    time.sleep(60)
                    rec = run(cfg, round_no, adopt)
                val = rec["val"]
                row.update(state="done", route=cfg["route"], train_seconds=rec.get("train_seconds"), steps=rec.get("steps"),
                           images_seen=rec.get("images_seen"), peak_gpu_gb=rec.get("peak_gpu_gb_reserved"),
                           val_rmse=float(val["rmse"]), rmse_per_question=val["rmse_per_question"],
                           n_missing=val.get("n_missing"), val_checks=rec.get("val_checks"),
                           best_rmse_before=best["val_rmse"] if best else None)
                if rec.get("driver_loss"):
                    row["driver_loss"] = rec["driver_loss"]
                if task.encoder:
                    row.update({key: rec[key] for key in ENCODER_FIELDS if key in rec})
            except Exception as exc:   # counts as a used run
                row.update(state="failed", error=str(exc)[-1500:], val_rmse=None)
                if "no driver was running" in str(exc):
                    row["driver_loss"] = "ended in an error by itself while no driver was running; counted as a failed run, not run again"
            if adopt:
                row["eval_seconds_note"] = "measured from the restart of the loop, not from the start of the run"
            row.update(accepted=False, eval_seconds=round(time.time() - start, 1))
            saved.write_text(json.dumps(row))
            new_rows[slot] = row

        threads = [threading.Thread(target=run_slot, args=(i,)) for i in range(len(cands))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        scored = [r for r in new_rows if r["state"] == "done"]
        if scored:
            top = min(scored, key=lambda r: r["val_rmse"])
            top["accepted"] = best is None or top["val_rmse"] < best["val_rmse"]
        with open(path, "a") as fh:
            for r in new_rows:
                fh.write(json.dumps(r) + "\n")
        rows = read_rows(path)
        log(generation=generation, size=len(cands), wanted=want, workers=[f"galaxy-{w}" for w in workers],
            rounds=[r["round"] for r in new_rows], seconds_waiting_for_workers=waited, proposer_seconds=proposer_seconds,
            seconds=round(time.time() - started), best_of_generation=min((r["val_rmse"] for r in scored), default=None),
            new_incumbent=any(r["accepted"] for r in new_rows))

    done = [r for r in rows if r["state"] == "done"]
    best = min(done, key=lambda r: r["val_rmse"]) if done else None
    pool.close()
    summary = {"complete": True, "rounds_run": len(rows), "best_val_rmse": best["val_rmse"] if best else None,
               "best_candidate": best["candidate"] if best else None, "best_round": best["round"] if best else None,
               "generation_sizes": [sum(1 for r in rows if r.get("generation", r["round"]) == g)
                                    for g in sorted({r.get("generation", r["round"]) for r in rows})],
               "versions": {"gepa": importlib.metadata.version("gepa")},
               "proposer": os.environ.get("PROPOSER_NAME", "unnamed")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
