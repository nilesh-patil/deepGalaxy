"""Members of the model ladder and one summary row per rung: ``ladder_members.csv`` and ``ladder_summary.csv``.

    python -m search.ladder_summary    (needs GZ2_DIR for the test labels)

Reads ``approaches.csv``, ``candidates.csv`` and ``program_search.csv`` in ``results/tables/``, the full-test
predictions (through ``search/ladder_common.py``) and the job records under ``results/jobs/``.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from . import ladder_common as lc
from . import ladder_cost as lcost

MEMBER_COLUMNS = [
    "rung",
    "kind",
    "approach",
    "job",
    "model",
    "stage",
    "variant",
    "val_rmse",
    "validation_set",
    "test_subset_rmse",
    "test_rmse",
    "collapsed_to_constant",
    "is_superseded",
    "has_full_test_predictions",
    "prediction_file",
    "is_representative",
    "is_rung_representative",
    "is_kind_representative",
    "representative_reason",
    *lc.METADATA_COLUMNS,
]

SUMMARY_COLUMNS = [
    "rung",
    "kind",
    "rung_label",
    "n_rows",
    "n_rows_with_test_rmse",
    "n_models",
    "n_jobs",
    "n_collapsed_to_constant",
    "representative_job",
    "representative_stage",
    "representative_model",
    "representative_variant",
    "representative_val_rmse",
    "representative_validation_set",
    "representative_reason",
    "representative_test_rmse",
    "representative_test_rmse_lo",
    "representative_test_rmse_hi",
    "best_test_rmse",
    "median_test_rmse",
    "worst_test_rmse",
    "constant_answer_rmse",
    "representative_own_constant_rmse",
    "representative_parameters",
    "representative_trainable_parameters",
    "representative_gpu_hours",
    "representative_gpu_hours_basis",
    "rung_gpu_hours",
    "rung_gpu_hours_basis",
    "n_candidates",
    "n_candidates_note",
    "n_resamples",
    "seed",
    "note",
    *lc.METADATA_COLUMNS,
]

PROMPT_ONLY_RUNGS = ("vlm_plain_prompt", "vlm_optimised_prompt", "vlm_prompt_program")


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _representative_parameters(results: Path, rung: str, member: dict) -> tuple[int | None, int | None, str]:
    """``(parameters, trainable_parameters, note)`` as recorded. The note says why a trainable count is missing."""
    job, stage = member["job"], member["stage"]
    job_dir = results / "jobs" / job
    info = _read_json(job_dir / "job.json") or {}

    params = member.get("parameters")
    if params is None:
        raw = info.get("model_params")
        if raw is not None:
            params = int(raw)

    trainable = member.get("trainable_parameters")
    note = ""
    if rung in PROMPT_ONLY_RUNGS:
        trainable = 0
    elif trainable is None:
        if stage.startswith("f_bestval"):
            rec = _read_json(job_dir / "bestval" / "record.json") or {}
            if rec.get("trainable_params") is not None:
                trainable = int(rec["trainable_params"])
        elif stage == "f":
            rec = _read_json(job_dir / "final" / "record.json") or {}
            if rec.get("trainable_params") is not None:
                trainable = int(rec["trainable_params"])
        if trainable is None:
            if rung in ("network_2018", "agent_networks"):
                note = "trainable_parameters not recorded separately (full network trained)"
            else:
                note = "trainable_parameters of the LoRA adapter not recorded in the text-route records"
    return params, trainable, note


def _candidate_route(cand: dict) -> str | None:
    """The configured route of a config-search candidate. Failed runs have it too."""
    cfg = cand.get("config") or {}
    return cfg.get("route") or cand.get("route")


def _rung_candidates(
    results: Path,
    rung: str,
    kind: str,
    group_rows: list[dict],
    all_rows: list[dict],
    candidates_rows: list[dict],
    program_search_rows: list[dict],
) -> tuple[int | None, str]:
    """Number of search candidates of a ``(rung, kind)`` group, and a note on what was counted."""
    jobs = sorted({r["job"] for r in group_rows})

    if rung in ("network_2018", "vlm_plain_prompt"):
        return None, "no search involved"

    if rung == "agent_networks":
        in_search = [r for r in candidates_rows if r["job"] in jobs]
        old_rules = [r for r in candidates_rows if r["job"] == "cnn-search (old rules)"]
        prop_trials = 0
        prop_cands = 0
        for j in ("cnn-search-dspy", "tf-search-dspy"):
            pr = _read_json(results / "jobs" / j / "proposer" / "record.json") or {}
            prop_trials += int(pr.get("calls_reaching_training") or 0)
            prop_cands += int(pr.get("candidates") or 0)
        return (
            len(in_search),
            (
                f"{len(in_search)} in-search candidates across {len(jobs)} file searches (20 each); "
                f"{len(old_rules)} old-rules runs of cnn-search outside the 20-candidate search excluded; "
                f"proposer GEPA also evaluated {prop_cands} proposer candidates via {prop_trials} 5-minute trials"
            ),
        )

    if rung == "vlm_optimised_prompt":
        n_cands = sum(
            len((_read_json(results / "jobs" / j / "prompt_search_d.json") or {}).get("candidates") or []) for j in jobs
        )
        return n_cands, f"total prompt candidates across {len(jobs)} DSPy GEPA runs (prompt_search_d.json)"

    if rung == "vlm_prompt_program":
        ps_a = [r for r in program_search_rows if r["variant"] == "A"]
        in_search = [r for r in ps_a if not (r.get("outside_the_search") or "").strip()]
        n_outside = len(ps_a) - len(in_search)
        return (
            len(in_search),
            f"{len(in_search)} in-search candidates across {len(jobs)} models (20 each); {n_outside} outside-the-search rows excluded",
        )

    if rung == "fine_tuned" and kind == "image_encoder_head":
        cand_rows = [r for r in candidates_rows if r["job"] in jobs]
        return len(cand_rows), f"config-search candidates across {len(jobs)} image-encoder jobs (20 each)"

    if rung == "fine_tuned" and kind == "vlm_head":
        head_cands = []
        text_cands = []
        for j in jobs:
            for c in _read_jsonl(results / "jobs" / j / "candidates.jsonl"):
                route = _candidate_route(c)
                if route == "head":
                    head_cands.append(c)
                elif route == "text":
                    text_cands.append(c)
                else:
                    raise AssertionError(f"unknown config-search route for {j} round {c.get('round')}: {route!r}")
        head_failed = sum(1 for c in head_cands if c.get("state") != "done")
        text_failed = sum(1 for c in text_cands if c.get("state") != "done")
        return (
            len(head_cands),
            (
                f"{len(head_cands) - head_failed} finished + {head_failed} failed head-route config-search candidates "
                f"across {len(jobs)} VLM jobs ({len(text_cands)} text-route candidates "
                f"[{len(text_cands) - text_failed} finished, {text_failed} failed] of the same searches counted under "
                "vlm_adapter_prompt)"
            ),
        )

    if rung == "fine_tuned" and kind == "vlm_adapter_prompt":
        vlm_jobs = sorted({r["job"] for r in all_rows if r["rung"] == "fine_tuned" and r["kind"] == "vlm_head"})
        text_cands = []
        for j in vlm_jobs:
            for c in _read_jsonl(results / "jobs" / j / "candidates.jsonl"):
                if _candidate_route(c) == "text":
                    text_cands.append(c)
        text_failed = sum(1 for c in text_cands if c.get("state") != "done")
        n_prompt = sum(
            len((_read_json(results / "jobs" / j / "prompt_search_b.json") or {}).get("candidates") or []) for j in jobs
        )
        return (
            n_prompt + len(text_cands),
            (
                f"{n_prompt} DSPy GEPA prompt candidates (prompt_search_b.json) across {len(jobs)} models + "
                f"{len(text_cands)} text-route adapter training candidates "
                f"({len(text_cands) - text_failed} finished, {text_failed} failed including qwen35-9b round 1) "
                f"across {len(vlm_jobs)} VLM jobs"
            ),
        )

    if rung == "fine_tuned" and kind == "vlm_text_search":
        ps_b = [r for r in program_search_rows if r["variant"] == "B"]
        in_search = [r for r in ps_b if not (r.get("outside_the_search") or "").strip()]
        n_outside = len(ps_b) - len(in_search)
        return (
            len(in_search),
            f"{len(in_search)} in-search candidates across {len(jobs)} models (20 each); {n_outside} outside-the-search rows excluded",
        )

    if rung == "fine_tuned" and kind == lc.WHOLE_RUNG:
        part_cands = []
        for sub_kind in lc.FINE_TUNED_KINDS:
            sub_rows = [r for r in group_rows if r["kind"] == sub_kind]
            c, _ = _rung_candidates(results, rung, sub_kind, sub_rows, all_rows, candidates_rows, program_search_rows)
            part_cands.append((sub_kind, c or 0))
        total_c = sum(c for _, c in part_cands)
        c_parts = " + ".join(f"{k} {c}" for k, c in part_cands)
        return total_c, f"sum of the four fine_tuned kinds ({c_parts})"

    raise ValueError(f"unsupported (rung, kind): {(rung, kind)!r}")


def _own_constant_rmse(pred: np.ndarray, targets: np.ndarray, votes: np.ndarray) -> float:
    """Full-test RMSE if every answer of ``pred`` is replaced by its own mean (the rule of ``vlm/checks.py``)."""
    from vlm.score import score

    p, _, _, _ = lc.scored_cells(pred, targets, votes)
    const = np.tile(p.mean(axis=0), (len(p), 1))
    return float(score(const, targets, votes)["rmse"])


def build_members(members: list[dict] | None = None, results: Path | None = None) -> list[dict]:
    """The rows of ``ladder_members.csv``."""
    rows = lc.load_members(results) if members is None else members
    meta = lc.metadata()
    out = []
    for m in rows:
        out.append(
            {
                "rung": m["rung"],
                "kind": m["kind"],
                "approach": m["approach"],
                "job": m["job"],
                "model": m["model"],
                "stage": m["stage"],
                "variant": m["variant"],
                "val_rmse": m["val_rmse"],
                "validation_set": m["validation_set"],
                "test_subset_rmse": m["test_subset_rmse"],
                "test_rmse": m["test_rmse"],
                "collapsed_to_constant": m["collapsed_to_constant"],
                "is_superseded": m["is_superseded"],
                "has_full_test_predictions": m["has_full_test_predictions"],
                "prediction_file": m["prediction_file"],
                "is_representative": m["is_representative"],
                "is_rung_representative": m["is_rung_representative"],
                "is_kind_representative": m["is_kind_representative"],
                "representative_reason": m["representative_reason"],
                **meta,
            }
        )
    return out


def build_summary(
    members: list[dict] | None = None,
    labels=None,
    results: Path | None = None,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
) -> list[dict]:
    """The rows of ``ladder_summary.csv``, one per representative."""
    base = results or lc.RESULTS
    rows = lc.load_members(base) if members is None else members
    lab = lc.load_test_labels() if labels is None else labels
    if lab is None:
        raise RuntimeError("GZ2_DIR is not set; test labels are required for ladder_summary.csv")
    _, targets, votes = lab

    reps = lc.representatives(rows, include_kinds=True, results=base)
    mean_err = lc.mean_predictor_errors(lab)
    const_ref_rmse = mean_err["rmse"]

    # Best, median, worst and representative RMSE all come from the stored predictions, as in ladder_vs_2018.csv. The
    # GPU hours use the definitions of ladder_cost, so they match ladder_cost.csv.
    unique_keys: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for r in reps:
        k = (r["job"], r["stage"])
        if k not in seen:
            seen.add(k)
            unique_keys.append(k)

    full_members = [r for r in rows if not r["is_superseded"] and r["test_rmse"] is not None]
    verified_rmse: dict[tuple[str, str], float] = {}
    errors_by_key: dict[tuple[str, str], dict] = {}
    own_const_by_key: dict[tuple[str, str], float] = {}
    cost_rows_by_key: dict[tuple[str, str], dict] = {}
    for m in full_members:
        key = (m["job"], m["stage"])
        pred, file_rmse = lc.load_verified_predictions(
            m["job"], m["stage"], recorded_rmse=m["test_rmse"], labels=lab, results=base
        )
        verified_rmse[key] = float(file_rmse)
        if key in seen:
            errors_by_key[key] = lc.per_galaxy_errors_from_arrays(pred, targets, votes)
            own_const_by_key[key] = _own_constant_rmse(pred, targets, votes)
        cost_rows_by_key[key] = {**m, **lcost.compute_row_costs(m, results=base)}

    cells = errors_by_key[unique_keys[0]]["cells"]
    for k in unique_keys[1:]:
        if not np.array_equal(errors_by_key[k]["cells"], cells):
            raise AssertionError(f"scored cells differ for {k}")
    sq_stack = np.stack([errors_by_key[k]["sq"] for k in unique_keys])
    boot_all = lc.resampled_rmse(sq_stack, cells, n=n_resamples, seed=seed)
    boot_by_key: dict[tuple[str, str], tuple[float, float]] = {}
    for idx, k in enumerate(unique_keys):
        lo, hi = np.percentile(boot_all[idx], [2.5, 97.5])
        boot_by_key[k] = (float(lo), float(hi))

    candidates_rows = _read_csv(base / "tables" / "candidates.csv")
    program_search_rows = _read_csv(base / "tables" / "program_search.csv")
    meta = lc.metadata()

    out = []
    for rep in reps:
        rung, kind = rep["rung"], rep["kind"]
        member = rep["member"]
        key = (rep["job"], rep["stage"])
        group = [r for r in rows if r["rung"] == rung and (kind == lc.WHOLE_RUNG or r["kind"] == kind)]
        ranked_full = [r for r in group if not r["is_superseded"] and r["test_rmse"] is not None]
        test_vals = [verified_rmse[(r["job"], r["stage"])] for r in ranked_full]
        n_collapsed = sum(1 for r in group if r.get("collapsed_to_constant") is True)
        n_superseded = sum(1 for r in group if r.get("is_superseded"))
        n_same_as = sum(1 for r in ranked_full if str(r.get("prediction_encoding") or "").startswith("same as "))

        params, trainable, param_note = _representative_parameters(base, rung, member)
        rep_costs = cost_rows_by_key[key]
        rep_gh = rep_costs["run_recorded_gpu_hours"]
        rep_gh_basis = (
            "recorded active GPU-hours of the representative run (matches ladder_cost.csv run_recorded_gpu_hours; "
            f"see ladder_cost.csv for total_recorded_gpu_hours and VM-hours): {rep_costs['recorded_gpu_hours_note']}"
        )
        group_cost_rows = [cost_rows_by_key[(r["job"], r["stage"])] for r in ranked_full]
        rung_gh, rung_gh_note, _, _ = lcost._rung_physical_totals(rung, kind, group_cost_rows, base)
        rung_gh_basis = (
            "deduplicated recorded active GPU-hours of the group (matches ladder_cost_summary.csv "
            f"rung_total_recorded_gpu_hours; see ladder_cost_summary.csv for VM-hours): {rung_gh_note}"
        )
        n_cands, n_cands_note = _rung_candidates(
            base, rung, kind, group, rows, candidates_rows, program_search_rows
        )

        notes = []
        if rep["n_validation_sets"] > 1:
            notes.append(
                f"rows of this {'rung' if kind == lc.WHOLE_RUNG else 'kind'} were read on {rep['n_validation_sets']} "
                f"different validation sets; this row gives the representative for {rep['validation_set']} "
                "(best/median/worst full-test RMSE span all full-test rows of the group)"
            )
        if member.get("collapsed_to_constant") is True:
            notes.append(
                "representative collapsed to a constant answer (|RMSE - own_constant_rmse| <= 0.002 on test_subset); "
                "kept by the validation-only rule"
            )
        if n_collapsed:
            notes.append(f"{n_collapsed} of {len(group)} rows collapsed to a constant answer")
        if n_superseded:
            notes.append(f"{n_superseded} superseded row(s) counted in n_rows, excluded from representative and test spread")
        if n_same_as:
            notes.append(f"{n_same_as} full-test row(s) share identical weights with another row (same_as alias)")
        if rung == "agent_networks":
            notes.append("n_models counts the 2 search families (CNN search, transformer search) across 6 search jobs")
        if rung == "fine_tuned" and kind == "vlm_adapter_prompt":
            notes.append("8 of 9 VLMs: qwen35-9b has no stage b because no text-route search run finished")
        if member.get("row_decided_after_test_scores_seen") == "yes":
            notes.append("representative row itself was decided after earlier test scores had been seen")
        if param_note:
            notes.append(param_note)

        label = lc.RUNG_LABELS[rung] if kind == lc.WHOLE_RUNG else lc.FINE_TUNED_KIND_LABELS[kind]
        lo, hi = boot_by_key[key]
        out.append(
            {
                "rung": rung,
                "kind": kind,
                "rung_label": label,
                "n_rows": len(group),
                "n_rows_with_test_rmse": len(ranked_full),
                "n_models": len({r["model"] for r in group if r.get("model")}),
                "n_jobs": len({r["job"] for r in group if r.get("job")}),
                "n_collapsed_to_constant": n_collapsed,
                "representative_job": rep["job"],
                "representative_stage": rep["stage"],
                "representative_model": rep["model"],
                "representative_variant": rep["variant"],
                "representative_val_rmse": rep["val_rmse"],
                "representative_validation_set": rep["validation_set"],
                "representative_reason": rep["reason"],
                "representative_test_rmse": errors_by_key[key]["rmse"],
                "representative_test_rmse_lo": lo,
                "representative_test_rmse_hi": hi,
                "best_test_rmse": min(test_vals) if test_vals else None,
                "median_test_rmse": statistics.median(test_vals) if test_vals else None,
                "worst_test_rmse": max(test_vals) if test_vals else None,
                "constant_answer_rmse": const_ref_rmse,
                "representative_own_constant_rmse": own_const_by_key[key],
                "representative_parameters": params,
                "representative_trainable_parameters": trainable,
                "representative_gpu_hours": rep_gh,
                "representative_gpu_hours_basis": rep_gh_basis,
                "rung_gpu_hours": rung_gh,
                "rung_gpu_hours_basis": rung_gh_basis,
                "n_candidates": n_cands,
                "n_candidates_note": n_cands_note,
                "n_resamples": n_resamples,
                "seed": seed,
                "note": "; ".join(notes),
                **meta,
            }
        )
    return out


def main() -> int:
    labels = lc.load_test_labels()
    if labels is None:
        print(
            "GZ2_DIR is not set (the test labels are needed): "
            "ladder_members.csv and ladder_summary.csv not rebuilt, existing files left"
        )
        return 0
    members = lc.load_members()
    lc.write_csv("ladder_members.csv", MEMBER_COLUMNS, build_members(members))
    lc.write_csv("ladder_summary.csv", SUMMARY_COLUMNS, build_summary(members, labels=labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
