"""Shared parts of the ladder analyses (``results/protocol_ladder.md``): the rung of each approach, the choice of a
representative from validation scores, checked per-galaxy errors, and galaxy bootstraps.

Reads ``tables/approaches.csv``, ``predictions/`` and ``jobs/`` under ``results/``, and the test labels (``GZ2_DIR``).
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import analysis, approaches, predictions

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")
TABLES = RESULTS / "tables"

PROTOCOL = "results/protocol_ladder.md"
DECIDED_AFTER = "yes"
METADATA_COLUMNS = ["decided_after_test_scores_seen", "protocol"]

RUNGS = (
    "network_2018",
    "agent_networks",
    "vlm_plain_prompt",
    "vlm_optimised_prompt",
    "vlm_prompt_program",
    "fine_tuned",
)

RUNG_LABELS = {
    "network_2018": "the retrained 2018 network",
    "agent_networks": "networks written by an agent in a search",
    "vlm_plain_prompt": "a vision-language model with a plain prompt",
    "vlm_optimised_prompt": "the same models with an optimised prompt",
    "vlm_prompt_program": "a prompt program found by a search",
    "fine_tuned": "fine-tuning (four kinds)",
}

FINE_TUNED_KINDS = (
    "image_encoder_head",
    "vlm_head",
    "vlm_adapter_prompt",
    "vlm_text_search",
)

FINE_TUNED_KIND_LABELS = {
    "image_encoder_head": "image encoder + head",
    "vlm_head": "fine-tuned vision-language model + head",
    "vlm_adapter_prompt": "DSPy prompt on a trained adapter (stage b)",
    "vlm_text_search": "text route trained, adapter and program searched together (variant B)",
}

WHOLE_RUNG = "all"

APPROACH_TO_RUNG: dict[str, tuple[str, str]] = {
    "the retrained 2018 network": ("network_2018", ""),
    "CNN search": ("agent_networks", ""),
    "transformer search": ("agent_networks", ""),
    "plain prompt (stage o)": ("vlm_plain_prompt", ""),
    "DSPy-optimised prompt (stage d)": ("vlm_optimised_prompt", ""),
    "DSPy program found by the search (variant A)": ("vlm_prompt_program", ""),
    "image encoder + head": ("fine_tuned", "image_encoder_head"),
    "fine-tuned vision-language model + head": ("fine_tuned", "vlm_head"),
    "DSPy prompt on a trained adapter (stage b)": ("fine_tuned", "vlm_adapter_prompt"),
    "text route trained, adapter and program searched together (variant B)": ("fine_tuned", "vlm_text_search"),
}

EXCLUDED_APPROACHES = ("post-training steps on runs that already exist",)

VAL_300 = approaches.VAL_300
VAL_POOL = approaches.VAL_POOL
VALIDATION_SETS = (VAL_300, VAL_POOL)

# bootstrap and tolerances as in search/analysis.py
N_RESAMPLES = analysis.N_RESAMPLES
SEED = analysis.SEED
EXACT = analysis.EXACT
ROUNDED = analysis.ROUNDED
resampled_rmse = analysis.resampled_rmse
paired_bootstrap = analysis.paired_bootstrap
scored_cells = analysis.scored_cells

_LABELS_CACHE: tuple[list[str], np.ndarray, np.ndarray] | None = None
_RECORDED_TEST_CACHE: dict[Path, dict[tuple[str, str], float]] = {}


def metadata() -> dict[str, str]:
    """Columns that every ladder table carries."""
    return {"decided_after_test_scores_seen": DECIDED_AFTER, "protocol": PROTOCOL}


def write_csv(name: str, columns: list[str], rows: list[dict], tables_dir: Path | None = None) -> Path:
    target = (tables_dir or TABLES) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n", extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({c: analysis.cell(r.get(c)) for c in columns})
    print(f"wrote {analysis.rel(target)}: {len(rows)} rows")
    return target


def _as_float(text) -> float | None:
    if text in ("", None):
        return None
    return float(text)


def _as_int(text) -> int | None:
    if text in ("", None):
        return None
    return int(float(text))


def _as_bool(text) -> bool | None:
    if text in ("", None):
        return None
    if isinstance(text, bool):
        return text
    if text == "True":
        return True
    if text == "False":
        return False
    raise ValueError(f"unexpected boolean cell: {text!r}")


def _validation_set_order(validation_set: str) -> tuple[int, str]:
    if validation_set in VALIDATION_SETS:
        return (VALIDATION_SETS.index(validation_set), validation_set)
    return (len(VALIDATION_SETS), validation_set)


def _stage_order(stage: str) -> tuple[int, str]:
    if stage in approaches.STAGE_ORDER:
        return (approaches.STAGE_ORDER.index(stage), stage)
    return (len(approaches.STAGE_ORDER), stage)


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def classify_approach(approach: str) -> tuple[str, str] | None:
    """``(rung, kind)`` of an ``approach`` cell. ``kind`` is empty outside ``fine_tuned``.

    None means the approach is not part of the ladder (post-training steps).
    """
    if approach in APPROACH_TO_RUNG:
        return APPROACH_TO_RUNG[approach]
    if approach in EXCLUDED_APPROACHES:
        return None
    raise ValueError(f"unknown approach in approaches.csv: {approach!r}")


def prediction_manifest(results: Path | None = None) -> dict[tuple[str, str, str], dict]:
    """``{(job, stage, split): row}`` of ``results/predictions/MANIFEST.csv``."""
    base = results or RESULTS
    path = base / "predictions" / "MANIFEST.csv"
    out: dict[tuple[str, str, str], dict] = {}
    if not path.exists():
        return out
    for row in _read_csv(path):
        if not row.get("job"):
            continue
        key = (row["job"], row["stage"], row["split"])
        if key in out:
            raise AssertionError(f"duplicate manifest entry for {key}")
        out[key] = row
    return out


def prediction_file(
    job: str,
    stage: str,
    split: str = "test",
    results: Path | None = None,
    manifest: dict[tuple[str, str, str], dict] | None = None,
) -> str | None:
    """Path of the stored predictions, or None if MANIFEST.csv has none."""
    base = results or RESULTS
    man = prediction_manifest(base) if manifest is None else manifest
    entry = man.get((job, stage, split))
    if not entry:
        return None
    rel_file = entry["file"]
    if not (base / "predictions" / rel_file).exists():
        raise AssertionError(f"MANIFEST.csv lists {rel_file} but the file does not exist")
    return f"results/predictions/{rel_file}"


def _is_same_as_alias(member: dict) -> bool:
    return str(member.get("prediction_encoding") or "").startswith("same as ")


def _select_group_representatives(rows: list[dict], scope: str) -> list[dict]:
    """Lowest ``val_rmse`` per validation set among rows with full-test predictions. Test scores are not used."""
    eligible = [
        r
        for r in rows
        if r.get("has_full_test_predictions")
        and not r.get("is_superseded")
        and r.get("val_rmse") is not None
        and r.get("validation_set")
    ]
    by_val_set: dict[str, list[dict]] = {}
    for r in eligible:
        by_val_set.setdefault(r["validation_set"], []).append(r)

    ordered_sets = sorted(by_val_set, key=_validation_set_order)
    n_val_sets = len(ordered_sets)
    out = []
    for vset in ordered_sets:
        group = by_val_set[vset]
        min_val = min(float(r["val_rmse"]) for r in group)
        tied = [r for r in group if float(r["val_rmse"]) == min_val]
        # ties: a primary file before an alias with the same weights, kept weights before last weights, then by name
        tied.sort(
            key=lambda r: (
                _is_same_as_alias(r),
                str(r["stage"]).endswith("_last"),
                r["job"],
                r["stage"],
                r["variant"],
            )
        )
        winner = tied[0]
        others = [f"{r['job']}/{r['stage']}" for r in tied[1:]]
        extras = []
        if n_val_sets > 1:
            extras.append("one representative per validation set")
        if others:
            same_note = (
                "identical weights"
                if all(_is_same_as_alias(r) for r in tied[1:])
                else "tie broken deterministically without test scores"
            )
            extras.append(f"tied with {', '.join(others)} ({same_note})")
        suffix = f" ({'; '.join(extras)})" if extras else ""
        reason = (
            f"{scope}: lowest val_rmse ({float(winner['val_rmse']):.6f}) among {len(group)} full-test rows "
            f"on {vset}{suffix}"
        )
        out.append(
            {
                "validation_set": vset,
                "n_eligible": len(group),
                "n_validation_sets": n_val_sets,
                "job": winner["job"],
                "stage": winner["stage"],
                "model": winner.get("model", ""),
                "variant": winner.get("variant", ""),
                "val_rmse": float(winner["val_rmse"]),
                "prediction_file": winner.get("prediction_file"),
                "reason": reason,
                "member": winner,
            }
        )
    return out


def representatives(
    members: list[dict] | None = None,
    include_kinds: bool = True,
    results: Path | None = None,
) -> list[dict]:
    """Representatives of every rung, and of every ``fine_tuned`` kind when ``include_kinds`` is set.

    They have the lowest ``val_rmse`` within a validation set. The kinds come before the whole rung (``kind == "all"``).
    """
    rows = load_members(results) if members is None else members
    out: list[dict] = []
    for rung in RUNGS:
        rung_rows = [r for r in rows if r["rung"] == rung]
        if rung == "fine_tuned" and include_kinds:
            for kind in FINE_TUNED_KINDS:
                kind_rows = [r for r in rung_rows if r.get("kind") == kind]
                for rec in _select_group_representatives(kind_rows, f"fine_tuned/{kind}"):
                    out.append({"rung": rung, "kind": kind, **rec})
        for rec in _select_group_representatives(rung_rows, rung):
            out.append({"rung": rung, "kind": WHOLE_RUNG, **rec})
    return out


def load_members(results: Path | None = None) -> list[dict]:
    """The rows of ``approaches.csv`` that belong to a rung, in a fixed order.

    Adds rung, kind, prediction file and the representative flags with their reasons.
    """
    base = results or RESULTS
    approaches_path = base / "tables" / "approaches.csv"
    man = prediction_manifest(base)
    members: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    for raw in _read_csv(approaches_path):
        classified = classify_approach(raw["approach"])
        if classified is None:
            continue
        rung, kind = classified
        job, stage = raw["job"], raw["stage"]
        if (job, stage) in seen_keys:
            raise AssertionError(f"duplicate (job, stage) in ladder rows of approaches.csv: {(job, stage)}")
        seen_keys.add((job, stage))
        entry = man.get((job, stage, "test"))
        pfile = prediction_file(job, stage, "test", results=base, manifest=man)
        superseded = approaches.is_superseded(raw)
        members.append(
            {
                "rung": rung,
                "kind": kind,
                "approach": raw["approach"],
                "order": int(raw["order"]),
                "job": job,
                "model": raw["model"],
                "stage": stage,
                "variant": raw["variant"],
                "val_rmse": _as_float(raw["val_rmse"]),
                "validation_set": raw["validation_set"],
                "test_subset_rmse": _as_float(raw["test_subset_rmse"]),
                "test_rmse": _as_float(raw["test_rmse"]),
                "constant_answer_rmse": _as_float(raw["constant_answer_rmse"]),
                "unparsed_values": _as_int(raw["unparsed_values"]),
                "collapsed_to_constant": _as_bool(raw["collapsed_to_constant"]),
                "gpu_hours": _as_float(raw["gpu_hours"]),
                "gpu_hours_note": raw["gpu_hours_note"],
                "job_vm_hours": _as_float(raw["job_vm_hours"]),
                "job_vm_hours_note": raw["job_vm_hours_note"],
                "train_seconds": _as_float(raw["train_seconds"]),
                "images_seen": _as_int(raw["images_seen"]),
                "parameters": _as_int(raw["parameters"]),
                "trainable_parameters": _as_int(raw["trainable_parameters"]),
                "row_decided_after_test_scores_seen": raw["decided_after_test_scores_seen"],
                "approaches_note": raw["note"],
                "source": raw["source"],
                "is_superseded": superseded,
                "has_full_test_predictions": pfile is not None,
                "prediction_file": pfile or "",
                "prediction_encoding": entry["encoding"] if entry else "",
            }
        )

    members.sort(
        key=lambda r: (
            RUNGS.index(r["rung"]),
            FINE_TUNED_KINDS.index(r["kind"]) if r["kind"] in FINE_TUNED_KINDS else -1,
            r["job"],
            _stage_order(r["stage"]),
            r["variant"],
        )
    )

    reps = representatives(members, include_kinds=True)
    rung_rep_reasons: dict[tuple[str, str], str] = {}
    kind_rep_reasons: dict[tuple[str, str], str] = {}
    for rec in reps:
        k = (rec["job"], rec["stage"])
        if rec["kind"] == WHOLE_RUNG:
            rung_rep_reasons[k] = rec["reason"]
        else:
            kind_rep_reasons[k] = rec["reason"]

    for m in members:
        k = (m["job"], m["stage"])
        rung_reason = rung_rep_reasons.get(k, "")
        kind_reason = kind_rep_reasons.get(k, "")
        m["is_rung_representative"] = bool(rung_reason)
        m["is_kind_representative"] = bool(kind_reason)
        m["is_representative"] = bool(rung_reason or kind_reason)
        m["representative_reason"] = "; ".join(x for x in (rung_reason, kind_reason) if x)
    return members


def load_test_labels() -> tuple[list[str], np.ndarray, np.ndarray] | None:
    """``(ids, targets, votes)`` of the test split, ordered as ``predictions.ids('test')``. None without labels."""
    global _LABELS_CACHE
    if _LABELS_CACHE is not None:
        return _LABELS_CACHE
    labels = analysis.test_labels()
    if labels is None:
        return None
    if labels[0] != predictions.ids("test"):
        raise AssertionError("test labels ids do not match results/predictions/ids/test.npz")
    _LABELS_CACHE = labels
    return _LABELS_CACHE


def _recorded_test_rmses(results: Path) -> dict[tuple[str, str], float]:
    resolved = results.resolve()
    if resolved not in _RECORDED_TEST_CACHE:
        table: dict[tuple[str, str], float] = {}
        path = results / "tables" / "approaches.csv"
        if path.exists():
            for row in _read_csv(path):
                if row["approach"] in EXCLUDED_APPROACHES:
                    continue
                val = _as_float(row["test_rmse"])
                if val is not None:
                    table[(row["job"], row["stage"])] = val
        _RECORDED_TEST_CACHE[resolved] = table
    return _RECORDED_TEST_CACHE[resolved]


def load_verified_predictions(
    job: str,
    stage: str,
    recorded_rmse: float | None = None,
    labels=None,
    results: Path | None = None,
) -> tuple[np.ndarray, float]:
    """Full-test predictions of ``(job, stage)`` and their RMSE, checked against the recorded one to 1e-9.

    Text files keep 4 decimals. If a score of the saved file exists (``analysis.saved_check``), that one must match to
    1e-9 and the recorded RMSE to 5e-5.
    """
    from vlm.score import score

    base = results or RESULTS
    lab = load_test_labels() if labels is None else labels
    if lab is None:
        raise RuntimeError("GZ2_DIR is not set; test labels are required to verify predictions")
    _, targets, votes = lab
    if not predictions.have(job, stage, "test"):
        raise FileNotFoundError(f"no full-test prediction file for {job}/{stage}")
    pred = predictions.load(job, stage, "test")
    kind = predictions.source_kind(job, stage, "test")
    got = float(score(pred, targets, votes)["rmse"])

    rec = recorded_rmse if recorded_rmse is not None else _recorded_test_rmses(base).get((job, stage))
    if rec is None:
        raise AssertionError(f"{job}/{stage}: no recorded full-test RMSE available for verification")

    if kind == "npy":
        if abs(got - rec) > EXACT:
            raise AssertionError(f"{job}/{stage}: file RMSE {got!r} differs from recorded {rec!r} by {abs(got - rec):.3e}")
    else:
        check_spec = analysis.saved_check(job, stage)
        if check_spec is not None:
            check_path, keys = check_spec
            saved_file = base / "jobs" / job / check_path
            if not saved_file.exists():
                raise AssertionError(f"{job}/{stage}: missing saved-file check {saved_file}")
            saved = json.loads(saved_file.read_text())
            for k in keys:
                saved = saved[k]
            if abs(got - float(saved)) > EXACT:
                raise AssertionError(
                    f"{job}/{stage}: file RMSE {got!r} differs from saved-file check {saved!r} by {abs(got - float(saved)):.3e}"
                )
            if abs(got - rec) > ROUNDED:
                raise AssertionError(
                    f"{job}/{stage}: 4-decimal file RMSE {got!r} differs from recorded {rec!r} by {abs(got - rec):.3e}"
                )
        else:
            if abs(got - rec) > EXACT:
                raise AssertionError(
                    f"{job}/{stage}: file RMSE {got!r} differs from recorded {rec!r} by {abs(got - rec):.3e}"
                )
    return pred, got


def per_galaxy_errors_from_arrays(pred: np.ndarray, targets: np.ndarray, votes: np.ndarray) -> dict:
    """Squared error and scored cells per galaxy, overall and per question, checked against ``vlm.score.score``."""
    from vlm.data import QUESTION_SLICES
    from vlm.score import score

    p, t, asked, _ = scored_cells(pred, targets, votes)
    sq_mat = np.where(asked, (p - np.where(asked, t, 0.0)) ** 2, 0.0)
    sq = sq_mat.sum(axis=1)
    cells = asked.sum(axis=1).astype(np.float64)

    official = score(pred, targets, votes)
    total_cells = float(cells.sum())
    rmse = math.sqrt(float(sq.sum()) / total_cells) if total_cells > 0 else float("nan")
    if not (math.isnan(rmse) and math.isnan(official["rmse"])):
        if abs(rmse - official["rmse"]) > EXACT:
            raise AssertionError(f"per-galaxy RMSE {rmse!r} disagrees with frozen scorer {official['rmse']!r}")

    per_question: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
    rmse_per_question: OrderedDict[str, float] = OrderedDict()
    sq_sum_check = 0.0
    cells_sum_check = 0.0
    for q, sl in QUESTION_SLICES.items():
        sq_q = sq_mat[:, sl].sum(axis=1)
        cells_q = asked[:, sl].sum(axis=1).astype(np.float64)
        per_question[q] = (sq_q, cells_q)
        n_q = float(cells_q.sum())
        rmse_q = math.sqrt(float(sq_q.sum()) / n_q) if n_q > 0 else float("nan")
        off_q = official["rmse_per_question"][q]
        if not (math.isnan(rmse_q) and math.isnan(off_q)):
            if abs(rmse_q - off_q) > EXACT:
                raise AssertionError(f"question {q}: per-galaxy RMSE {rmse_q!r} disagrees with frozen scorer {off_q!r}")
        rmse_per_question[q] = rmse_q
        sq_sum_check += float(sq_q.sum())
        cells_sum_check += n_q

    if abs(sq_sum_check - float(sq.sum())) > EXACT * max(1.0, float(sq.sum())):
        raise AssertionError("per-question squared-error sums do not add up to the overall sum")
    if int(round(cells_sum_check)) != int(round(total_cells)):
        raise AssertionError("per-question cell counts do not add up to the overall cell count")

    return {
        "rmse": rmse,
        "sq": sq,
        "cells": cells,
        "per_question": per_question,
        "rmse_per_question": rmse_per_question,
    }


def per_galaxy_errors(
    job: str,
    stage: str,
    recorded_rmse: float | None = None,
    labels=None,
    results: Path | None = None,
) -> dict:
    base = results or RESULTS
    lab = load_test_labels() if labels is None else labels
    if lab is None:
        raise RuntimeError("GZ2_DIR is not set; test labels are required")
    _, targets, votes = lab
    rec = recorded_rmse if recorded_rmse is not None else _recorded_test_rmses(base).get((job, stage))
    pred, file_rmse = load_verified_predictions(job, stage, recorded_rmse=rec, labels=lab, results=base)
    err = per_galaxy_errors_from_arrays(pred, targets, votes)
    if abs(err["rmse"] - file_rmse) > EXACT:
        raise AssertionError(f"{job}/{stage}: per-galaxy RMSE {err['rmse']!r} differs from scorer {file_rmse!r}")
    err["job"] = job
    err["stage"] = stage
    err["recorded_rmse"] = rec
    err["prediction_file"] = prediction_file(job, stage, "test", results=base) or predictions.shown(job, stage, "test")
    return err


def mean_predictor_errors(labels=None) -> dict:
    """Per-galaxy test errors of the training mean, the constant answer."""
    from vlm.data import train_answer_means

    lab = load_test_labels() if labels is None else labels
    if lab is None:
        raise RuntimeError("GZ2_DIR is not set; test labels are required")
    ids, targets, votes = lab
    means = np.tile(train_answer_means().astype(np.float64), (len(ids), 1))
    err = per_galaxy_errors_from_arrays(means, targets, votes)
    err["job"] = "mean predictor"
    err["stage"] = "train_answer_means"
    err["prediction_file"] = "vlm/splits/train_answer_means.txt"
    return err


def _ci(draws: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(draws, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return float("nan"), float("nan")
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_rmse(
    sq: np.ndarray,
    cells: np.ndarray,
    n: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict:
    sq = np.asarray(sq, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.float64)
    point = math.sqrt(float(sq.sum()) / float(cells.sum()))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = resampled_rmse(sq, cells, n=n, seed=seed)[0]
    lo, hi = _ci(boot)
    return {"rmse": point, "rmse_lo": lo, "rmse_hi": hi, "n_resamples": n, "seed": seed}


def bootstrap_paired_rmse(
    sq_a: np.ndarray,
    sq_b: np.ndarray,
    cells: np.ndarray,
    n: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict:
    sq_a = np.asarray(sq_a, dtype=np.float64)
    sq_b = np.asarray(sq_b, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.float64)
    tot = float(cells.sum())
    rmse_a = math.sqrt(float(sq_a.sum()) / tot)
    rmse_b = math.sqrt(float(sq_b.sum()) / tot)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = resampled_rmse(np.stack([sq_a, sq_b]), cells, n=n, seed=seed)
    deltas = boot[0] - boot[1]
    finite = deltas[np.isfinite(deltas)]
    lo, hi = _ci(finite)
    share = float(np.mean(finite < 0)) if len(finite) else float("nan")
    return {
        "rmse_a": rmse_a,
        "rmse_b": rmse_b,
        "delta": rmse_a - rmse_b,
        "delta_lo": lo,
        "delta_hi": hi,
        "share_below_zero": share,
        "n_resamples": n,
        "seed": seed,
    }


def bootstrap_weighted_mean(
    num: np.ndarray,
    den: np.ndarray | None = None,
    n: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict:
    """Galaxy bootstrap of ``sum(num) / sum(den)``, or of the mean when ``den`` is None.

    Draws the same galaxies per seed as ``search.analysis.resampled_rmse``.
    """
    num = np.asarray(num, dtype=np.float64)
    size = len(num)
    den_arr = np.ones(size, dtype=np.float64) if den is None else np.asarray(den, dtype=np.float64)
    point = float(num.sum()) / float(den_arr.sum())
    rng = np.random.default_rng(seed)
    chunk = analysis.CHUNK
    boot = np.empty(n, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        for start in range(0, n, chunk):
            m = min(chunk, n - start)
            idx = rng.integers(0, size, size=(m, size))
            counts = np.bincount(
                (idx + (np.arange(m) * size)[:, None]).ravel(), minlength=m * size
            ).reshape(m, size).astype(np.float64)
            boot[start:start + m] = (counts @ num) / (counts @ den_arr)
    lo, hi = _ci(boot)
    return {"value": point, "lo": lo, "hi": hi, "n_resamples": n, "seed": seed}
