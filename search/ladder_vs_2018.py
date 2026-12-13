"""Every ladder member against the 2018 network on the full test split: ``results/tables/ladder_vs_2018.csv``.

    python -m search.ladder_vs_2018

The reference is the representative of rung ``network_2018`` (``baseline/recomputed_bn_best``). Each member gets a row
for the whole score (``all``), one per question, and a ``count`` row with the number of questions on which it is better,
worse or not separated.

``delta`` is the member's RMSE minus the reference's, so negative is better. The interval is a paired bootstrap with
10,000 galaxy resamples, and the verdict depends on whether it excludes zero.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from . import ladder_common as lc
from . import question_tree

TABLE_NAME = "ladder_vs_2018.csv"
REF_RUNG = "network_2018"
QUESTIONS: tuple[str, ...] = tuple(question_tree.QUESTIONS)
SCOPES: tuple[str, ...] = ("all",) + QUESTIONS
ROW_QUESTIONS: tuple[str, ...] = SCOPES + ("count",)

COUNT_NOTE = (
    "counts over the 10 scored questions of search/question_tree.py "
    "(the odd-feature follow-up question is not scored)"
)

COLUMNS: list[str] = [
    "rung",
    "kind",
    "job",
    "model",
    "stage",
    "variant",
    "validation_set",
    "val_rmse",
    "is_representative",
    "is_rung_representative",
    "is_kind_representative",
    "ref_rung",
    "ref_job",
    "ref_stage",
    "question",
    "n_galaxies",
    "n_cells",
    "rmse",
    "ref_rmse",
    "delta",
    "delta_lo",
    "delta_hi",
    "share_galaxies_lower_error",
    "share_resamples_below_zero",
    "verdict",
    "questions_better",
    "questions_worse",
    "questions_not_separated",
    "n_resamples",
    "seed",
    "note",
    "source",
    *lc.METADATA_COLUMNS,
]


def verdict(delta_lo: float, delta_hi: float) -> str:
    if not (math.isfinite(delta_lo) and math.isfinite(delta_hi)):
        return "not separated"
    if delta_hi < 0.0:
        return "better"
    if delta_lo > 0.0:
        return "worse"
    return "not separated"


def reference_representative(members: list[dict]) -> dict:
    reps = [
        r
        for r in lc.representatives(members, include_kinds=False)
        if r["rung"] == REF_RUNG and r["kind"] == lc.WHOLE_RUNG
    ]
    if len(reps) != 1:
        raise AssertionError(f"expected exactly 1 representative for {REF_RUNG}, found {len(reps)}")
    return reps[0]


def ordered_members(members: list[dict]) -> list[dict]:
    """Members with full-test predictions in display order: by rung and kind, representatives first."""
    eligible = [
        (idx, m)
        for idx, m in enumerate(members)
        if m.get("has_full_test_predictions") and not m.get("is_superseded")
    ]
    eligible.sort(
        key=lambda pair: (
            lc.RUNGS.index(pair[1]["rung"]),
            lc.FINE_TUNED_KINDS.index(pair[1]["kind"]) if pair[1]["kind"] in lc.FINE_TUNED_KINDS else -1,
            not pair[1].get("is_representative", False),
            lc.VALIDATION_SETS.index(pair[1]["validation_set"])
            if pair[1].get("validation_set") in lc.VALIDATION_SETS
            else len(lc.VALIDATION_SETS),
            pair[0],
        )
    )
    return [m for _, m in eligible]


def _member_note(member: dict, is_reference: bool) -> str:
    parts: list[str] = []
    if is_reference:
        parts.append("reference set (compared with itself)")
    if member.get("representative_reason"):
        parts.append(str(member["representative_reason"]))
    enc = str(member.get("prediction_encoding") or "")
    if enc.startswith("same as "):
        parts.append(f"identical predictions ({enc})")
    return "; ".join(parts)


def _scope_arrays(err: dict, scope: str) -> tuple[np.ndarray, np.ndarray, float]:
    if scope == "all":
        return err["sq"], err["cells"], float(err["rmse"])
    sq_q, cells_q = err["per_question"][scope]
    return sq_q, cells_q, float(err["rmse_per_question"][scope])


def compare_error_dicts(
    members: list[dict],
    errors: list[dict],
    ref_idx: int,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
) -> list[dict]:
    """Table rows of ``members`` against ``members[ref_idx]``.

    One bootstrap per scope covers all members. The same seed draws the same galaxies, so the numbers equal those of
    ``ladder_common.bootstrap_paired_rmse`` on each pair.
    """
    if len(members) != len(errors):
        raise ValueError("members and errors must have the same length")
    if not (0 <= ref_idx < len(members)):
        raise ValueError(f"ref_idx {ref_idx} out of range for {len(members)} members")

    ref_member = members[ref_idx]
    ref_err = errors[ref_idx]
    meta = lc.metadata()

    # one stacked bootstrap per scope, on identical cells
    scope_stats: dict[str, dict] = {}
    for scope in SCOPES:
        _, ref_cells, _ = _scope_arrays(ref_err, scope)
        sq_list: list[np.ndarray] = []
        rmses: list[float] = []
        for idx, err in enumerate(errors):
            sq_i, cells_i, rmse_i = _scope_arrays(err, scope)
            if not np.array_equal(cells_i, ref_cells):
                raise AssertionError(
                    f"{members[idx]['job']}/{members[idx]['stage']} ({scope}): scored cells differ from reference"
                )
            sq_list.append(np.asarray(sq_i, dtype=np.float64))
            rmses.append(rmse_i)

        sq_stack = np.stack(sq_list, axis=0)
        cells_arr = np.asarray(ref_cells, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot = lc.resampled_rmse(sq_stack, cells_arr, n=n_resamples, seed=seed)

        scope_stats[scope] = {
            "sq": sq_stack,
            "cells": cells_arr,
            "scored_mask": cells_arr > 0.0,
            "n_galaxies": int(np.count_nonzero(cells_arr > 0.0)),
            "n_cells": int(round(float(cells_arr.sum()))),
            "rmses": rmses,
            "boot": boot,
        }

    # the questions must add up to the whole score
    all_cells = scope_stats["all"]["n_cells"]
    q_cells_sum = sum(scope_stats[q]["n_cells"] for q in QUESTIONS)
    if q_cells_sum != all_cells:
        raise AssertionError(f"per-question cell count sum {q_cells_sum} != whole-score cells {all_cells}")
    for i, m in enumerate(members):
        whole_rmse = scope_stats["all"]["rmses"][i]
        sq_from_q = sum(scope_stats[q]["n_cells"] * (scope_stats[q]["rmses"][i] ** 2) for q in QUESTIONS)
        rebuilt_rmse = math.sqrt(sq_from_q / all_cells)
        if abs(rebuilt_rmse - whole_rmse) > lc.EXACT:
            raise AssertionError(
                f"{m['job']}/{m['stage']}: per-question RMSEs rebuild {rebuilt_rmse!r}, whole score {whole_rmse!r}"
            )

    rows: list[dict] = []
    ref_file = ref_err.get("prediction_file") or ref_member.get("prediction_file") or ""
    for i, m in enumerate(members):
        is_ref = i == ref_idx
        err_file = errors[i].get("prediction_file") or m.get("prediction_file") or ""
        source = ref_file if err_file == ref_file else "; ".join(x for x in (err_file, ref_file) if x)
        base_note = _member_note(m, is_ref)
        base = {
            "rung": m["rung"],
            "kind": m["kind"],
            "job": m["job"],
            "model": m["model"],
            "stage": m["stage"],
            "variant": m["variant"],
            "validation_set": m["validation_set"],
            "val_rmse": m["val_rmse"],
            "is_representative": bool(m.get("is_representative", False)),
            "is_rung_representative": bool(m.get("is_rung_representative", False)),
            "is_kind_representative": bool(m.get("is_kind_representative", False)),
            "ref_rung": ref_member["rung"],
            "ref_job": ref_member["job"],
            "ref_stage": ref_member["stage"],
            "n_resamples": n_resamples,
            "seed": seed,
            "source": source,
            **meta,
        }

        q_counts = {"better": 0, "worse": 0, "not separated": 0}
        for scope in SCOPES:
            st = scope_stats[scope]
            rmse_i = st["rmses"][i]
            rmse_ref = st["rmses"][ref_idx]
            if is_ref:
                delta = 0.0
                delta_lo = 0.0
                delta_hi = 0.0
                share_galaxies = 0.0
                share_boot = 0.0
                v = "not separated"
            else:
                delta = float(rmse_i - rmse_ref)
                deltas = st["boot"][i] - st["boot"][ref_idx]
                finite = deltas[np.isfinite(deltas)]
                if len(finite):
                    lo_val, hi_val = np.percentile(finite, [2.5, 97.5])
                    delta_lo, delta_hi = float(lo_val), float(hi_val)
                    share_boot = float(np.mean(finite < 0.0))
                else:
                    delta_lo, delta_hi, share_boot = float("nan"), float("nan"), float("nan")
                mask = st["scored_mask"]
                share_galaxies = float(np.mean(st["sq"][i, mask] < st["sq"][ref_idx, mask])) if mask.any() else float("nan")
                v = verdict(delta_lo, delta_hi)

            if scope != "all":
                q_counts[v] += 1

            rows.append(
                {
                    **base,
                    "question": scope,
                    "n_galaxies": st["n_galaxies"],
                    "n_cells": st["n_cells"],
                    "rmse": rmse_i,
                    "ref_rmse": rmse_ref,
                    "delta": delta,
                    "delta_lo": delta_lo,
                    "delta_hi": delta_hi,
                    "share_galaxies_lower_error": share_galaxies,
                    "share_resamples_below_zero": share_boot,
                    "verdict": v,
                    "questions_better": None,
                    "questions_worse": None,
                    "questions_not_separated": None,
                    "note": base_note,
                }
            )

        if sum(q_counts.values()) != len(QUESTIONS):
            raise AssertionError(f"question verdict counts do not add up to {len(QUESTIONS)}")

        count_note = "; ".join(x for x in (base_note, COUNT_NOTE) if x)
        rows.append(
            {
                **base,
                "question": "count",
                "n_galaxies": None,
                "n_cells": None,
                "rmse": None,
                "ref_rmse": None,
                "delta": None,
                "delta_lo": None,
                "delta_hi": None,
                "share_galaxies_lower_error": None,
                "share_resamples_below_zero": None,
                "verdict": None,
                "questions_better": q_counts["better"],
                "questions_worse": q_counts["worse"],
                "questions_not_separated": q_counts["not separated"],
                "note": count_note,
            }
        )
    return rows


def build(
    labels=None,
    results: Path | None = None,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
) -> list[dict]:
    base = results or lc.RESULTS
    lab = lc.load_test_labels() if labels is None else labels
    if lab is None:
        raise RuntimeError("GZ2_DIR is not set; test labels are required to build ladder_vs_2018.csv")

    members = lc.load_members(results=base)
    ref = reference_representative(members)
    full_members = ordered_members(members)
    ref_key = (ref["job"], ref["stage"])
    ref_indices = [i for i, m in enumerate(full_members) if (m["job"], m["stage"]) == ref_key]
    if len(ref_indices) != 1:
        raise AssertionError(f"reference {ref_key} not found uniquely among full-test members")
    ref_idx = ref_indices[0]

    errors = [
        lc.per_galaxy_errors(m["job"], m["stage"], recorded_rmse=m["test_rmse"], labels=lab, results=base)
        for m in full_members
    ]
    return compare_error_dicts(full_members, errors, ref_idx, n_resamples=n_resamples, seed=seed)


def main() -> int:
    labels = lc.load_test_labels()
    if labels is None:
        print(f"GZ2_DIR is not set (the test labels are needed): {TABLE_NAME} not rebuilt, existing file left")
        return 0
    rows = build(labels=labels)
    lc.write_csv(TABLE_NAME, COLUMNS, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
