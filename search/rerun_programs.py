"""Stages ``p`` and ``t`` of ``search/rerun.py``: the program searches, run again from ``results/`` on one GPU.

    python -m search.rerun <job> p     variant A's winner on the model as shipped, scored on the first --val-n galaxies
                                       of the validation pool and compared with its score on the 300
    python -m search.rerun <job> t     variant B's final: the winner's training pairs are recorded again, its adapter is
                                       trained for as long as the kept reading had trained, and the final program (from
                                       before or after GEPA) is scored on the second 300

``--test`` and ``--full-test`` work as in ``search/rerun.py``. They need the pass file of the search,
``program_search/winner_check.json`` or ``text_search/final_check.json``.

Training runs in the locked environment of the model (``vlm``, ``lfm3`` for lfm3-vl-2b) and candidate code in
``search``. Output goes to ``runs/rerun/<job>/<p|t>``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results" / "jobs"
PIXI = ["pixi", "run", "--frozen"]
PORT = 8000


def _env(model: str) -> str:
    from vlm.models import MODELS

    return MODELS[model].env


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _run(env: str, task: str, *args) -> None:
    cmd = [*PIXI, "-e", env, task, *[str(x) for x in args]]
    print("+", " ".join(cmd[3:]), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


class Endpoint:
    """The model served on this machine during the scoring, with an adapter for ``t``."""

    def __init__(self, model: str, name: str, log: Path, adapter: Path | None = None):
        args = ["--model", model, "--name", name, "--port", str(PORT)]
        if adapter is not None:
            args += ["--adapter", str(adapter / "adapter"), "--config", str(adapter / "config.yaml")]
        self.name, self.base = name, f"http://127.0.0.1:{PORT}/v1"
        self.log = open(log, "w")
        self.proc = subprocess.Popen([*PIXI, "-e", _env(model), "serve", *args], cwd=REPO, stdout=self.log,
                                     stderr=subprocess.STDOUT)

    def __enter__(self):
        for _ in range(360):
            if self.proc.poll() is not None:
                raise SystemExit(f"the endpoint stopped; see {self.log.name}")
            try:
                with urllib.request.urlopen(self.base + "/models", timeout=5):
                    return self
            except OSError:
                time.sleep(5)
        raise SystemExit("the endpoint did not come up within 30 minutes")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def _score(job: str, saved: Path, split: str, n: int | None, out: Path, endpoint: Endpoint, check: Path | None) -> dict:
    args = ["--score-saved", saved, "--split", split, "--out", out, "--job", job, "--api-base", endpoint.base,
            "--served-name", endpoint.name] + (["--n", n] if n else [])
    if split in ("test_subset", "test"):
        if check is None or not check.is_file():
            raise SystemExit(f"the {split} split is scored only with the pass file the search's scoring needed ({check})")
        args += ["--winner-check", check]
    _run("search", "program-run", *args)
    rec = _read(out / "record.json")
    return {"state": rec.get("state"), "rmse": (rec.get("result") or {}).get("rmse"),
            "n": (rec.get("result") or {}).get("n_galaxies"), "unparsed": rec.get("unparsed")}


def rerun_program(a, info: dict, out: Path) -> dict:
    job, model, numbers = a.job, info["model"], info.get("numbers") or {}
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"job": job, "what": a.what}
    if a.what == "p":
        src = RESULTS / job / "program_search"
        if not (src / "winner" / "candidate.py").exists():
            raise SystemExit(f"{job} has no winner of a search over programs in results/")
        saved, check, adapter = src / "winner", src / "winner_check.json", None
        split, n = "val", a.val_n
        result["recorded_val_rmse"] = _read(src / "summary.json").get("winner_val_rmse") if a.val_n == 300 else None
    else:
        src = RESULTS / job / "text_search"
        for name in ("gepa/result.json", "two_hour/result.json", "two_hour/plan.json", "winner/config.yaml"):
            if not (src / name).exists():
                raise SystemExit(f"{job}: results/jobs/{job}/text_search/{name} is missing; nothing to rerun")
        gepa, two, summary = _read(src / "gepa" / "result.json"), _read(src / "two_hour" / "result.json"), \
            _read(src / "summary.json")
        given = _read(src / "given.json") if (src / "given.json").exists() else {}
        # no model needed
        winner_rows = [json.loads(line) for line in (src / "candidates.jsonl").read_text().splitlines() if line.strip()]
        winner = next(r for r in winner_rows if r["round"] == summary["winner_round"])
        state = REPO / given["state"] if winner.get("given_file") and given.get("state") else None
        limits = summary.get("limits") or {}
        _run("search", "program-run", "--candidate", src / "winner" / "candidate.py", "--out", out / "record", "--job",
             job, "--record-only", "--no-optimise", "--record-n", limits.get("record_n", 20000), "--record-seconds",
             limits.get("record_seconds", 300), *(["--state", state] if state else []))
        seconds = two["train_seconds"] * two["kept_reading"] / two["readings"]
        result.update(kept_reading=two["kept_reading"], readings=two["readings"], train_seconds=seconds)
        _run(_env(model), "train-requests", "--pairs", out / "record" / "record" / "pairs.jsonl", "--config",
             src / "winner" / "config.yaml", "--out", out / "train", "--train-seconds", seconds, "--readings", 0)
        adapter = out / "train"
        final = src / ("gepa" if gepa["final_program"] == "after GEPA" else "winner")
        saved = out / "final_saved"
        saved.mkdir(exist_ok=True)
        for name in ("candidate.py", "program.json"):
            shutil.copyfile(final / name, saved / name)
        if (src / "winner" / "stored_prompt.txt").exists():
            shutil.copyfile(src / "winner" / "stored_prompt.txt", saved / "stored_prompt.txt")
        check = src / "final_check.json"
        split, n = "val_second", a.val_n
        result.update(final_program=gepa["final_program"],
                      recorded_val_rmse=(gepa["after_rmse_second_300"] if gepa["final_program"] == "after GEPA"
                                         else gepa["before_rmse_second_300"]) if a.val_n == 300 else None)
    name = f"{model}@rerun-{a.what}"
    with Endpoint(model, name, out / "serve.log", adapter) as endpoint:
        res = _score(job, saved, split, n, out / "val", endpoint, None)
        result.update(split=split, rerun_val_rmse=res["rmse"], rerun_val_n=res["n"], rerun_val_unparsed=res["unparsed"])
        if a.test:
            result["test_rmse"] = _score(job, saved, "test_subset", None, out / "test", endpoint, check)["rmse"]
        if a.full_test:
            result["test_full_rmse"] = _score(job, saved, "test", None, out / "test_full", endpoint, check)["rmse"]
    result["recorded_test_rmse"] = numbers.get(f"{a.what}_test_rmse")
    result["recorded_test_full_rmse"] = numbers.get(f"{a.what}_full_test_rmse")
    for key, rec, new in (("val_difference", "recorded_val_rmse", "rerun_val_rmse"),
                          ("test_difference", "recorded_test_rmse", "test_rmse"),
                          ("test_full_difference", "recorded_test_full_rmse", "test_full_rmse")):
        if result.get(rec) is not None and result.get(new) is not None:
            result[key] = result[new] - result[rec]
    return result
