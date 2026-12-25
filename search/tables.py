"""Rebuild the tables in ``results/tables`` from the job records in ``results/jobs``, with the standard library only.

    python -m search.tables

    stages.csv         one row per job, stage and split: RMSE, constant-answer checks, source
    later_runs.csv     the later two-hour runs, with the scores of the kept and the last weights (f_bestval on the
                       winning file's own input code, shared_f_* on the shared loader)
    readings.csv       validation readings of those runs, every 5 minutes
    candidates.csv     one row per search run
    ids_read.csv       images opened by a run, counted against the validation pool and the test split
    models.csv         parameters of each job's model, and where the number comes from
    figure_size.csv    parameters and RMSE per split, one row per job and stage
    figure_search.csv  score of every search run and the best so far

Numbers a job lists under "scored early by accident" are left out.
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from . import job_folders

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")   # another folder, for a dry run
STAGE_COLUMNS = ["job", "model", "stage", "split", "n", "rmse", "rmse_constant", "mean_answer_correlation",
                 "share_identical", "unparsed_values", "environment", "source", "weights", "seed", "training_data", "input_code", "note"]
WEIGHTS = {"kept": "the reading with the lowest RMSE on the validation pool (2,000)", "last": "the last weights"}
READING_COLUMNS = ["job", "stage", "seed", "training_data", "input_code", "reading", "minute", "images_seen", "images_seen_gz2", "training_loss", "val_rmse",
                   "val_pool_rmse", "kept", "last", "weights_from", "source"]
SETS = ("gz2", "gz_desi", "gz_hubble", "gz_candels")
RUN_COLUMNS = (["job", "model", "stage", "seed", "training_data", "input_code", "steps", "train_seconds", "images_seen"]
               + [f"images_seen_{s}" for s in SETS]
               + ["passes_over_gz2_train", "images_per_second", "images_per_second_after_first_step", "readings", "kept_reading",
                  "kept_minute", "kept_images_seen", "seconds_copying_inside_clock", "seconds_scoring_readings_after_clock"]
               + [f"{w}_{s}_rmse" for w in WEIGHTS for s in ("val", "val_pool", "test_subset", "test")]
               + ["selection", "note", "source"])
CANDIDATE_COLUMNS = ["job", "round", "generation", "slot", "generation_size", "worker", "worker_reused_from", "kind",
                     "category", "proposer_setting", "infrastructure_note", "state", "val_rmse", "rmse_constant", "mean_answer_correlation", "share_identical", "images_seen",
                     "steps", "train_seconds", "params", "accepted", "candidate", "parent", "repairs", "driver_loss",
                     "tokens_per_image", "sequence_length", "formulation_input", "formulation_output", "output_rule",
                     "transformer_check", "source"]
IDS_COLUMNS = ["job", "run", "split", "images_opened", "distinct_ids", "in_validation_pool", "in_official_test_split",
               "in_test_subset", "sha256_of_sorted_ids", "source"]


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def environment_of(record: dict | None) -> str:
    env = (record or {}).get("environment") or {}
    sha = env.get("pixi_lock_sha256")
    if sha and sha != "pre-pixi":
        return f"pixi {env.get('pixi_environment')} {sha[:12]}"
    return "pre-pixi" if record else ""


def stage_rows(job: str, info: dict, folder: Path) -> list[dict]:
    numbers, checks, rows = info.get("numbers") or {}, info.get("checks") or {}, []
    later_stages = info.get("later_stages") or {}
    for key, value in numbers.items():
        m = re.fullmatch(r"(\w+?)_(val|valpool|test)_rmse", key)
        if not m or value is None:
            continue
        stage, where = m.groups()
        full = stage.endswith("_full")
        split = {"val": "val", "valpool": "val_pool"}.get(where) or ("test" if full else "test_subset")
        chk = checks.get(f"{stage}_{where}") or numbers.get(f"{stage}_{where}_checks") or numbers.get(f"{stage}_checks") or {}
        record = folder / "records" / f"test_{stage}.json"
        rec = json.loads(record.read_text()) if where == "test" and record.exists() else None
        name = stage[:-5] if full else stage
        base = next((s for s in later_stages if name in (f"{s}_kept", f"{s}_last")), None)   # set for a later run
        if base:
            rec = json.loads((folder / later_stages[base] / "record.json").read_text())
            # test data is scored later, from the stored weights
            scored = folder / later_stages[base] / "stored_scores.json"
            if where == "test" and scored.exists():
                rec = json.loads(scored.read_text())
            which = name[len(base) + 1:]
            later = {"weights": f"{WEIGHTS[which]}: reading {numbers.get(f'{name}_reading')} of {numbers.get(f'{base}_readings')}, "
                                f"minute {numbers.get(f'{name}_minute')}",
                     "seed": numbers.get(f"{base}_seed"), "training_data": numbers.get(f"{base}_training_data"),
                     "input_code": numbers.get(f"{base}_input_code"), "note": numbers.get(f"{base}_note"),
                     "source": f"results/jobs/{job}/{later_stages[base]}/" + ("stored_scores.json" if where == "test" and scored.exists() else "record.json")}
        else:
            later = {}
        rows.append({"job": job, "model": info.get("model", ""), "stage": stage[:-5] if full else stage, "split": split,
                     "n": chk.get("n") or numbers.get(f"{stage}_test_n" if where == "test" else "") or {"val": 300, "valpool": 2000}.get(where, ""),
                     "rmse": value, "rmse_constant": chk.get("rmse_constant"),
                     "mean_answer_correlation": chk.get("mean_answer_correlation"),
                     "share_identical": chk.get("share_identical"),
                     "unparsed_values": numbers.get(f"{stage}_{where}_unparsed"),
                     "environment": environment_of(rec), "source": f"results/jobs/{job}/job.json"} | later)
    return rows


def reading_rows(job: str, info: dict, folder: Path) -> list[dict]:
    out, numbers = [], info.get("numbers") or {}
    for stage, sub in (info.get("later_stages") or {}).items():
        rec = json.loads((folder / sub / "record.json").read_text())
        kept = rec["readings"]["best_on_val_pool"]["reading"]
        per_set, total = numbers.get(f"{stage}_images_seen_per_set") or {}, numbers.get(f"{stage}_images_seen")
        for r in rec["readings"]["curve"]:
            gz2 = r["images_seen"] * per_set["gz2"] // total if per_set.get("gz2") and total else None   # a batch has a fixed share
            out.append({"job": job, "stage": stage, "seed": numbers.get(f"{stage}_seed"), "training_data": numbers.get(f"{stage}_training_data"),
                        "input_code": numbers.get(f"{stage}_input_code"), "reading": r["reading"], "minute": r["minute"],
                        "images_seen": r["images_seen"], "images_seen_gz2": gz2, "training_loss": r["loss"], "val_rmse": r["val_rmse"],
                        "val_pool_rmse": r["val_pool_rmse"], "kept": r["reading"] == kept, "last": bool(r.get("last")),
                        "weights_from": r["weights_from"], "source": f"results/jobs/{job}/{sub}/record.json"})
    return out


def run_rows(job: str, info: dict) -> list[dict]:
    """One row per later two-hour run."""
    out, numbers = [], info.get("numbers") or {}
    for stage, sub in (info.get("later_stages") or {}).items():
        n = lambda key: numbers.get(f"{stage}_{key}")
        per_set = n("images_seen_per_set") or {}
        scoring = [n("seconds_scoring_val_subset_after_clock"), n("seconds_scoring_rest_of_pool_after_clock")]
        row = {"job": job, "model": info.get("model", ""), "stage": stage, "seed": n("seed"), "training_data": n("training_data"),
               "input_code": n("input_code"), "steps": n("steps"), "train_seconds": n("train_seconds"), "images_seen": n("images_seen"),
               "passes_over_gz2_train": n("passes_over_gz2_train"), "images_per_second": n("images_per_second"),
               "images_per_second_after_first_step": n("images_per_second_after_first_step"), "readings": n("readings"),
               "kept_reading": n("kept_reading"), "kept_minute": n("kept_minute"), "kept_images_seen": n("kept_images_seen"),
               "seconds_copying_inside_clock": n("seconds_copying_inside_clock"),
               "seconds_scoring_readings_after_clock": round(sum(scoring), 1) if all(s is not None for s in scoring) else None,
               "selection": "kept = lowest RMSE on the 2,000-galaxy validation pool among the readings; no test data read during the run",
               "note": n("note"), "source": f"results/jobs/{job}/{sub}/record.json"}
        row.update({f"images_seen_{s}": per_set.get(s, 0 if per_set else None) for s in SETS})
        for w in WEIGHTS:
            for split, key in (("val", "val"), ("val_pool", "valpool"), ("test_subset", "test"), ("test", "full_test")):
                row[f"{w}_{split}_rmse"] = n(f"{w}_{key}_rmse")
        out.append(row)
    return out


def candidate_rows(job: str, rows: list[dict], source: str = "candidates.jsonl") -> list[dict]:
    out = []
    for r in rows:
        chk = r.get("val_checks") or {}
        loss = r.get("driver_loss")
        out.append({"job": job, "round": r.get("round"), "generation": r.get("generation", r.get("round")),
                    "slot": r.get("slot", 1), "generation_size": r.get("generation_size", 1),
                    "worker": r.get("worker", "first"), "worker_reused_from": r.get("worker_reused_from"),
                    "kind": r.get("route") or r.get("family"), "category": r.get("category"),
                    "proposer_setting": r.get("proposer_setting"), "infrastructure_note": r.get("infrastructure_note"),
                    "state": r.get("state"), "val_rmse": r.get("val_rmse"),
                    "rmse_constant": chk.get("rmse_constant"), "mean_answer_correlation": chk.get("mean_answer_correlation"),
                    "share_identical": chk.get("share_identical"), "images_seen": r.get("images_seen"),
                    "steps": r.get("steps"), "train_seconds": r.get("train_seconds"), "params": r.get("params"),
                    "accepted": r.get("accepted"), "candidate": r.get("candidate"), "parent": r.get("parent"),
                    "repairs": r.get("repairs"), "driver_loss": json.dumps(loss) if isinstance(loss, dict) else loss,
                    # set by the formulation search only
                    "tokens_per_image": r.get("tokens_per_image"), "sequence_length": r.get("sequence_length"),
                    "formulation_input": r.get("formulation_input"), "formulation_output": r.get("formulation_output"),
                    "output_rule": r.get("output_rule"), "transformer_check": r.get("transformer_check"),
                    "source": f"results/jobs/{job}/{source}"})
    return out


def ids_rows(job: str, folder: Path) -> list[dict]:
    out = []
    for r in read_rows(folder / "ids_read.jsonl"):
        for split, c in (r.get("ids_read") or {}).items():
            if isinstance(c, dict):
                out.append(dict({k: c.get(k) for k in IDS_COLUMNS[3:9]}, job=job, run=r.get("run"), split=split,
                                source=f"results/jobs/{job}/ids_read.jsonl"))
    return out
MODEL_COLUMNS = ["job", "model", "kind", "framework", "parameters", "parameters_source", "search_runs", "best_round", "state"]


def encoder_count_note(job: str, loaded: int) -> str:
    """Parameter counts of an encoder job's final run. A learned position embedding depends on the image size, so the
    encoder's count can differ from the first load."""
    path = RESULTS / "jobs" / job / "final" / "record.json"
    if not path.exists():
        return ""
    r = json.loads(path.read_text())
    enc, head, total, trainable = (r.get(k) for k in ("encoder_params", "head_params", "params_total", "trainable_params"))
    if None in (enc, head, total, trainable):
        return ""
    px, how = (r.get("config") or {}).get("image_size"), r.get("encoder_training")
    lora = trainable - head if how == "lora" else 0
    rest = total - enc - head - lora
    if rest < 0:
        raise AssertionError(f"{job}: the final record's parameter counts do not add up")
    parts = [f"encoder {enc:,}", f"head {head:,}"] + ([f"LoRA {lora:,}"] if lora else []) + \
        ([f"{rest:,} integer index entries"] if rest else [])
    out = (f"; the final run ({px} px, encoder {'trained through LoRA' if how == 'lora' else 'fine-tuned in full' if how == 'full' else how}) counts "
           f"{' + '.join(parts)} = {total:,}, of which {trainable:,} trainable")
    if enc != loaded:
        out += (f"; its encoder count differs from the {loaded:,} above because the learned position embedding has "
                f"one entry per image token, and the final's image size gives a different number of tokens")
    return out


def model_row(job: str, info: dict) -> dict:
    n = info.get("numbers", {})
    for key, source in [("model_params", info.get("model_params_source")),
                        ("encoder_params", "counted when the encoder was loaded (trained head not included)"),
                        ("f_params", "counted on the winning file's model in its two-hour run"),
                        ("params", "counted on the model in the recorded run")]:
        value = info.get(key, n.get(key))
        if value is not None:
            break
    else:
        value = source = None
    if key == "encoder_params" and value is not None:
        source += encoder_count_note(job, int(value))
    return {"job": job, "model": info.get("model"), "kind": info.get("kind"), "framework": info.get("framework"),
            "parameters": value, "parameters_source": source, "search_runs": info.get("search_runs"),
            "best_round": info.get("best_round"), "state": info.get("state")}


SIZE_COLUMNS = ["job", "model", "parameters", "stage", "val_rmse", "val_pool_rmse", "test_subset_rmse", "test_rmse",
                "test_subset_rmse_constant", "test_subset_unparsed_values", "parameters_source"]
SEARCH_COLUMNS = ["job", "round", "generation", "kind", "state", "val_rmse", "accepted", "best_val_rmse_so_far"]


def size_rows(stages: list[dict], models: list[dict]) -> list[dict]:
    """One row per job and stage, with the splits as columns."""
    params = {m["job"]: m["parameters"] for m in models}
    sources = {m["job"]: m["parameters_source"] for m in models}
    out: dict[tuple, dict] = {}
    for r in stages:
        row = out.setdefault((r["job"], r["stage"]), {"job": r["job"], "model": r["model"], "parameters": params.get(r["job"]),
                                                      "stage": r["stage"], "parameters_source": sources.get(r["job"])})
        row[f"{r['split']}_rmse"] = r["rmse"]
        if r["split"] == "test_subset":
            row["test_subset_rmse_constant"], row["test_subset_unparsed_values"] = r["rmse_constant"], r["unparsed_values"]
    return list(out.values())


def search_rows(candidates: list[dict]) -> list[dict]:
    """Every search run in order, with the best score of its job so far."""
    out, best = [], {}
    for r in candidates:
        if r["val_rmse"] is not None and r["state"] == "done":
            best[r["job"]] = min(best.get(r["job"], r["val_rmse"]), r["val_rmse"])
        out.append({k: r[k] for k in ("job", "round", "generation", "kind", "state", "val_rmse", "accepted")}
                   | {"best_val_rmse_so_far": best.get(r["job"])})
    return out


def write_csv(path: Path, columns: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def main():
    stages, candidates, ids, models, readings, runs = [], [], [], [], [], []
    for folder in job_folders.dirs(RESULTS):
        if not (folder / "job.json").exists():
            continue
        job, info = folder.name, json.loads((folder / "job.json").read_text())
        stages += stage_rows(job, info, folder)
        readings += reading_rows(job, info, folder)
        runs += run_rows(job, info)
        candidates += candidate_rows(job, read_rows(folder / "candidates.jsonl"))
        candidates += candidate_rows(job + " (old rules)", read_rows(folder / "old_rules" / "candidates.jsonl"), "old_rules/candidates.jsonl")
        ids += ids_rows(job, folder)
        models.append(model_row(job, info))
    write_csv(RESULTS / "tables" / "stages.csv", STAGE_COLUMNS, stages)
    write_csv(RESULTS / "tables" / "readings.csv", READING_COLUMNS, readings)
    write_csv(RESULTS / "tables" / "later_runs.csv", RUN_COLUMNS, runs)
    write_csv(RESULTS / "tables" / "candidates.csv", CANDIDATE_COLUMNS, candidates)
    write_csv(RESULTS / "tables" / "ids_read.csv", IDS_COLUMNS, ids)
    write_csv(RESULTS / "tables" / "models.csv", MODEL_COLUMNS, models)
    write_csv(RESULTS / "tables" / "figure_size.csv", SIZE_COLUMNS, size_rows(stages, models))
    write_csv(RESULTS / "tables" / "figure_search.csv", SEARCH_COLUMNS, search_rows(candidates))
    print(json.dumps({"stage_rows": len(stages), "candidate_rows": len(candidates), "ids_read_rows": len(ids)}))


if __name__ == "__main__":
    main()
