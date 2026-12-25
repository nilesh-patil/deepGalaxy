"""Search over the fine-tuning config with ``gepa.optimize_anything``.

    python -m search.config_search --job qwen3.5-0.8b --rounds 20 --train-seconds 1200 --val-n 500
    python -m search.config_search --job toy --synthetic --rounds 6      # plumbing test, no GPU

A candidate is one YAML config (``vlm/config.py``), trained for a fixed time and scored on the validation subset. GEPA
maximises, so the score is ``1 - RMSE``. ``candidates.jsonl`` has all runs, GEPA's own result only the accepted ones.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import hashlib
import json
import os
import math
import subprocess
import threading
import time
from pathlib import Path

import yaml

from vlm import config as cfgmod

from . import remote
from .reflect import proposer_setting

REPO = Path(__file__).resolve().parent.parent

OBJECTIVE = (
    "Find the fine-tuning config that gives the lowest validation RMSE on Galaxy Zoo 2 vote fractions "
    "for one fixed vision-language model. The reported score is 1 - RMSE, higher is better."
)

BACKGROUND = """\
The parameter is a YAML config for a LoRA fine-tuning run. Each evaluation trains for a fixed
wall-clock budget on one 24 GB GPU and then scores 30 predicted vote fractions (10 questions)
against volunteer vote fractions on a fixed validation subset. The budget is wall-clock, so a
config that makes each step slower sees fewer images.

Keys you may set (anything else is rejected; do not change `model`):
  route: text | head        text = the model writes the fractions; head = a small regression
                            head on the last hidden state trained with MSE
  prompt: seed | compact | head | <any literal prompt text>
  answer_format: named | compact      (text route) how target fractions are written
  image_size: null or an integer 64..1024   square resize before the image processor
  processor_kwargs: mapping forwarded to the image processor (image token budget, tiling)
  lora_rank: 1..256
  lora_layers: attn | all
  train_vision: true | false          also adapt the vision tower and connector
  lr: 1e-6..1e-2          head_lr: 1e-6..1e-1 (head route)     head_width: 16..4096
  batch_size: 1..64       grad_accum: 1..16     warmup_steps: 0..500    weight_decay: 0..0.3
  grad_checkpoint: true | false       recompute activations in the backward pass (slower steps, more fits in memory)
  augment: none | flip | flip_rot90 | flip_rot
  max_new_tokens: 32..512 (text route, generation at scoring time)
  seed: integer

Feedback after each run reports steps taken, images seen, peak GPU memory, first and last
training loss, validation RMSE overall and per question, and how many answers could not be
parsed (text route). An out-of-memory or invalid config scores 0.

Reply with the complete new YAML config and nothing else inside the ``` block.
"""


# Starting config per model: text route, the largest batch that was measured to fit on a 22 GB card (effective batch 8
# through gradient accumulation) and a moderate number of image tokens. The search may change all of it.
_SMOL = {"processor_kwargs": {"size": {"longest_edge": 1024}}}
SEEDS = {
    "smolvlm-256m": {"batch_size": 8, **_SMOL},
    "lfm2.5-vl-450m": {"batch_size": 8},
    "smolvlm-500m": {"batch_size": 8, **_SMOL},
    "qwen3.5-0.8b": {"batch_size": 8, "image_size": 448},
    "lfm2.5-vl-1.6b": {"batch_size": 8},
    "lfm3-vl-2b": {"batch_size": 8},
    "smolvlm2-2.2b": {"batch_size": 4, "grad_accum": 2, "processor_kwargs": {"size": {"longest_edge": 768}}},
    "qwen3.5-2b": {"batch_size": 4, "grad_accum": 2, "image_size": 448},
    "qwen3.5-4b": {"batch_size": 2, "grad_accum": 4, "image_size": 448},
    "gemma-4-e2b": {"batch_size": 2, "grad_accum": 4},
    "qwen3.5-9b": {"batch_size": 1, "grad_accum": 8, "image_size": 448},
}


def candidate_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode()).hexdigest()[:12]


def config_diff(base: dict, new: dict) -> dict:
    return {k: [base.get(k), new.get(k)] for k in sorted(set(base) | set(new)) if base.get(k) != new.get(k)}


def synthetic_run(cfg: dict, _round_no: int, _adopt: bool = False) -> dict:
    """A made-up response surface to test the loop without a GPU. Not a result."""
    rmse = 0.30
    rmse -= 0.05 if cfg["route"] == "head" else 0.0
    rmse += 0.02 * abs(math.log10(cfg["lr"]) + 3.7)
    rmse -= 0.01 if cfg["augment"] in ("flip_rot90", "flip_rot") else 0.0
    rmse += 0.01 * abs(math.log2(cfg["lora_rank"]) - 5) / 5
    per_q = {q: round(rmse + 0.01 * i, 4) for i, q in enumerate(["smooth-or-featured", "bar", "spiral-arm-count"])}
    return {"steps": 100, "images_seen": 800, "train_seconds": 1.0, "peak_gpu_gb_reserved": 5.0,
            "first_loss": 1.0, "last_loss": 0.5,
            "val": {"rmse": round(rmse, 4), "rmse_per_question": per_q, "n_missing": 0}, "synthetic": True}


def remote_run_factory(job: str, stage_dir: str, train_seconds: float, val_n: int, max_steps: int | None = None,
                       vm: str | None = None, module: str = "vlm.train_lora"):
    """Returns ``run(cfg, round_no)``, which trains one config on a VM with ``module`` and returns its record."""

    def ssh(command: str, stdin: bytes | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
        return subprocess.run([str(REPO / "cloud" / "ssh.sh"), vm or job, command], input=stdin,
                              capture_output=True, timeout=timeout)

    def state_of(out: str, cfg: dict) -> str:
        """done, running, crashed (traceback in the log), stopped (neither record nor traceback), none or unknown."""
        last = module.rsplit(".", 1)[-1]   # as it shows in the process list
        proc = ssh(f"cd ~/galaxy || exit 9; cat {out}/config.yaml 2>/dev/null; echo; "
                   f"if [ -s {out}/record.json ]; then echo STATE=done; "
                   f"elif pgrep -f '[.]{last} --config {out}/' > /dev/null; then echo STATE=running; "
                   f"elif grep -q Traceback {out}/log.txt 2>/dev/null; then echo STATE=crashed; "
                   f"elif [ -e {out}/log.txt ]; then echo STATE=stopped; else echo STATE=none; fi", timeout=120)
        text = proc.stdout.decode(errors="replace")
        if "STATE=" not in text:
            return "unknown"
        there, state = text.rsplit("STATE=", 1)
        state = state.strip()
        if state != "none" and yaml.safe_load(there) != cfg:   # left on the disk by an earlier run of that name
            if state == "running":   # do not move a folder that is being written
                return "unknown"
            ssh(f"cd ~/galaxy && mv {out} {out}_other_config_$(date +%s)")
            return "none"
        return state

    def run(cfg: dict, round_no: int, adopt: bool = False) -> dict:
        """``adopt``: an earlier driver may have started the run. Collect it, wait for it, or run it once more if it
        stopped without an error."""
        out = f"{stage_dir}/round_{round_no:02d}"
        note = None
        if adopt:
            state = state_of(out, cfg)
            if state == "unknown":
                raise RuntimeError("the VM did not answer")
            if state == "running":
                note = "was training when its driver stopped; finished on its VM and collected by the next driver"
                deadline = time.time() + (train_seconds or 600) + 3600
                while state in ("running", "unknown") and time.time() < deadline:
                    time.sleep(30)
                    state = state_of(out, cfg)
            elif state == "done":
                note = "finished on its VM while no driver was running; collected by the next driver"
            if state == "done":
                rec = json.loads(ssh(f"cat ~/galaxy/{out}/record.json", timeout=120).stdout.decode(errors="replace"))
                rec["driver_loss"] = note
                return rec
            if state == "crashed":
                tail = ssh(f"tail -n 15 ~/galaxy/{out}/log.txt", timeout=120).stdout.decode(errors="replace")
                raise RuntimeError("TRAIN-FAILED (the run ended in an error by itself while no driver was running; "
                                   "counted as a failed run, not run again)\n" + tail[-1200:])
            if state == "stopped":
                ssh(f"cd ~/galaxy && mv {out} {out}_interrupted")
                note = "interrupted by driver loss; re-run once with the same config"
            elif state == "none":
                note = "proposed before the driver was lost, started after a new driver took over"
        ssh(f"mkdir -p ~/galaxy/{out} && cat > ~/galaxy/{out}/config.yaml", stdin=yaml.safe_dump(cfg).encode())
        budget = f"--max-steps {max_steps}" if max_steps else f"--train-seconds {train_seconds}"
        cmd = (f"cd ~/galaxy || exit 9; (while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) > /dev/null 2>&1 & BEAT=$!; "
               + remote.python(job, f"-m {module} --config {out}/config.yaml --out {out} {budget} --val-n {val_n}")
               + f" > {out}/log.txt 2>&1; RC=$?; kill $BEAT; "
               f"if [ $RC -eq 0 ]; then cat {out}/record.json; else echo TRAIN-FAILED; tail -n 15 {out}/log.txt; fi")
        proc = ssh(cmd, timeout=(train_seconds or 600) + 3600)
        text = proc.stdout.decode(errors="replace")
        if "TRAIN-FAILED" in text or proc.returncode != 0:
            raise RuntimeError(text[-1500:] or proc.stderr.decode(errors="replace")[-1500:])
        rec = json.loads(text[text.index("{"):])
        if note:
            rec["driver_loss"] = note
        return rec

    return run


class Search:
    def __init__(self, run_fn, log_dir: Path, seed_text: str):
        self.run_fn, self.log_dir = run_fn, log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.seed_cfg = cfgmod.parse(seed_text)
        self.round = 0
        self.best = None  # (rmse, hash, cfg)
        self.lock = threading.Lock()

    def _append(self, name: str, row: dict) -> None:
        with open(self.log_dir / name, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def evaluate(self, candidate: str):
        with self.lock:  # one training run at a time
            self.round += 1
            round_no, h = self.round, candidate_hash(candidate)
            row = {"round": round_no, "candidate": h, "parent": self.best[1] if self.best else None}
            start = time.time()
            try:
                cfg = cfgmod.parse(candidate)
                if cfg["model"] != self.seed_cfg["model"]:
                    raise ValueError("the model may not be changed")
                row.update(config=cfg, diff_vs_seed=config_diff(self.seed_cfg, cfg),
                           diff_vs_parent=config_diff(self.best[2], cfg) if self.best else {}, seed=cfg["seed"])
                rec = self.run_fn(cfg, round_no)
            except Exception as exc:  # invalid config, out of memory, crashed run
                row.update(state="failed", error=str(exc)[-1500:], eval_seconds=round(time.time() - start, 1),
                           val_rmse=None, accepted=False)
                self._append("candidates.jsonl", row)
                return 0.0, {"Error": row["error"], "Feedback": "This config did not produce a score."}
            val = rec["val"]
            rmse = float(val["rmse"])
            accepted = self.best is None or rmse < self.best[0]
            row.update(state="done", route=cfg["route"], train_seconds=rec.get("train_seconds"), steps=rec.get("steps"),
                       images_seen=rec.get("images_seen"), peak_gpu_gb=rec.get("peak_gpu_gb_reserved"),
                       val_rmse=rmse, rmse_per_question=val["rmse_per_question"], n_missing=val.get("n_missing"),
                       accepted=accepted, eval_seconds=round(time.time() - start, 1),
                       best_rmse_before=self.best[0] if self.best else None)
            self._append("candidates.jsonl", row)
            if accepted:
                self.best = (rmse, h, cfg)
            worst = sorted(val["rmse_per_question"].items(), key=lambda kv: -kv[1])[:3]
            feedback = (
                f"Validation RMSE {rmse:.4f} (best so far {self.best[0]:.4f}). "
                f"Worst questions: " + ", ".join(f"{q} {v:.3f}" for q, v in worst) + ". "
                f"{rec.get('steps')} steps, {rec.get('images_seen')} images seen, "
                f"peak GPU memory {rec.get('peak_gpu_gb_reserved')} GB of 22.5, "
                f"training loss {rec.get('first_loss')} -> {rec.get('last_loss')}, "
                f"{val.get('n_missing')} unparsed answer cells."
            )
            side = {"scores": {"one_minus_rmse": 1.0 - rmse}, "Feedback": feedback,
                    "rmse_per_question": val["rmse_per_question"]}
            return 1.0 - rmse, side

    def history_text(self) -> str:
        path = self.log_dir / "candidates.jsonl"
        if not path.exists():
            return ""
        lines = []
        for line in path.read_text().splitlines():
            r = json.loads(line)
            what = json.dumps(r.get("diff_vs_seed") or {}) if r.get("config") else "(invalid config)"
            if r["state"] == "done":
                verdict = f"RMSE {r['val_rmse']:.4f} ({'kept' if r['accepted'] else 'rejected'}), {r.get('images_seen')} images"
            else:
                verdict = "FAILED: " + (r.get("error") or "")[-200:].replace("\n", " ")
            lines.append(f"run {r['round']}: changes vs first config {what} -> {verdict}")
        return ("\n\nAll runs so far (each line: changes against the first config -> result). "
                "Do not repeat a config that was already tried:\n" + "\n".join(lines))

    def with_history(self, reflect):
        def call(prompt):
            extra = self.history_text()
            if isinstance(prompt, str):
                return reflect(prompt + extra)
            return reflect(list(prompt) + [{"role": "user", "content": extra}] if extra else prompt)

        return call

    def budget_spent(self, rounds: int):
        """Stop once ``rounds`` training runs have started. Cache hits do not count."""
        return lambda *args, **kwargs: self.round >= rounds

    # GEPA calls these
    def on_candidate_accepted(self, event):
        self._append("events.jsonl", {"event": "accepted", "iteration": event["iteration"],
                                      "new_score": event["new_score"], "parents": list(event["parent_ids"])})

    def on_candidate_rejected(self, event):
        self._append("events.jsonl", {"event": "rejected", "iteration": event["iteration"],
                                      "old_score": event["old_score"], "new_score": event["new_score"],
                                      "reason": event["reason"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="job name; the VM is galaxy-<job>")
    ap.add_argument("--seed-config", help="YAML file to start from (default: the built-in defaults)")
    ap.add_argument("--model")
    ap.add_argument("--rounds", type=int, default=20, help="training runs in total, the seed config included")
    ap.add_argument("--train-seconds", type=float, default=1200)
    ap.add_argument("--max-steps", type=int, help="smoke tests only: fixed step count instead of wall-clock")
    ap.add_argument("--val-n", type=int, default=500)
    ap.add_argument("--synthetic", action="store_true", help="made-up scores, for testing the loop")
    ap.add_argument("--out")
    a = ap.parse_args()

    from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything

    from .reflect import reflection_callable

    out = Path(a.out or REPO / "runs" / a.job / "f")
    seed = yaml.safe_load(Path(a.seed_config).read_text()) if a.seed_config else dict(SEEDS.get(a.model, {}))
    if a.model:
        seed["model"] = a.model
    seed_cfg = cfgmod.validate(seed)
    seed_text = yaml.safe_dump(seed_cfg, sort_keys=False)
    run_fn = synthetic_run if a.synthetic else remote_run_factory(
        a.job, f"runs/{a.job}/f", a.train_seconds, a.val_n, a.max_steps)
    search = Search(run_fn, out, seed_text)

    result = optimize_anything(
        seed_candidate=seed_text,
        evaluator=search.evaluate,
        objective=OBJECTIVE,
        background=BACKGROUND,
        config=GEPAConfig(
            engine=EngineConfig(run_dir=str(out / "gepa"), parallel=False, max_workers=1,
                                cache_evaluation=True, candidate_selection_strategy="current_best",
                                raise_on_exception=False, seed=0),
            reflection=ReflectionConfig(reflection_lm=search.with_history(reflection_callable())),
            stop_callbacks=search.budget_spent(a.rounds),
            callbacks=[search],
        ),
    )
    best = result.best_candidate
    best_text = best if isinstance(best, str) else next(iter(best.values()))
    (out / "best_config.yaml").write_text(best_text)
    summary = {"rounds_run": search.round, "best_val_rmse": search.best[0] if search.best else None,
               "best_candidate": search.best[1] if search.best else None,
               "versions": {"gepa": importlib.metadata.version("gepa")},
               "proposer": os.environ.get("PROPOSER_NAME", "unnamed"),
               "proposer_setting": proposer_setting()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
