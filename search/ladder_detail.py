"""Detail tables of the model ladder, written to ``results/tables/``.

    ladder_kind_by_votes.csv       error by first-question majority and vote-count bin
    ladder_pairs.csv               every pair of representatives, with the verdict from its interval and whether both
                                   were selected in the same way (``fair_comparison``)
    ladder_decomposition.csv       counting-noise floor (F_lo, F_hi), gap closed from the training-mean predictor, and
                                   the MSE split into bias2, scale2 and unexplained
    ladder_question_by_kind.csv    RMSE per question, for smooth and for featured-or-disk galaxies
    ladder_examples_questions.csv  votes and predictions per answer for the galaxies of ladder_examples.csv
    ladder_throughput.csv          parameters, training time, steps and images of the fitted networks and heads

A representative is the run ``ladder_common`` chose for a rung or kind. Intervals are 95%, from 10,000 galaxy resamples
with seed 0.

    python -m search.ladder_detail
"""

from __future__ import annotations

import csv
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

from . import (
    analyses,
    analysis,
    approaches,
    ladder_common as lc,
    ladder_disagreement as ld,
    ladder_vs_2018 as lv,
    question_tree,
)

GZ2_TRAIN_ROWS = 170377
QUESTION_BY_KIND_CLASSES = ("smooth", "featured-or-disk")
QUESTIONS: tuple[str, ...] = tuple(question_tree.QUESTIONS)

KIND_BY_VOTES_COLUMNS: list[str] = [
    "rung",
    "kind",
    "validation_set",
    "job",
    "stage",
    "model",
    "first_question_majority",
    "first_question_label",
    "vote_count_bin",
    "vote_count_label",
    "n_galaxies",
    "n_cells",
    "mean_cells_per_galaxy",
    "mean_per_galaxy_error",
    "mean_per_galaxy_error_lo",
    "mean_per_galaxy_error_hi",
    "delta_vs_2018",
    "delta_vs_2018_lo",
    "delta_vs_2018_hi",
    "pooled_mse",
    "pooled_mse_lo",
    "pooled_mse_hi",
    "pooled_rmse",
    "pooled_rmse_lo",
    "pooled_rmse_hi",
    "delta_pooled_rmse_vs_2018",
    "delta_pooled_rmse_vs_2018_lo",
    "delta_pooled_rmse_vs_2018_hi",
    "n_resamples",
    "seed",
    "note",
    *lc.METADATA_COLUMNS,
]

PAIRS_COLUMNS: list[str] = [
    "rung_a",
    "kind_a",
    "validation_set_a",
    "job_a",
    "stage_a",
    "model_a",
    "rung_b",
    "kind_b",
    "validation_set_b",
    "job_b",
    "stage_b",
    "model_b",
    "n_galaxies",
    "n_cells",
    "rmse_a",
    "rmse_b",
    "delta",
    "delta_lo",
    "delta_hi",
    "share_first_lower",
    "share_resamples_below_zero",
    "verdict",
    "fair_comparison",
    "n_resamples",
    "seed",
    "note",
    *lc.METADATA_COLUMNS,
]

DECOMPOSITION_COLUMNS: list[str] = [
    "rung",
    "kind",
    "validation_set",
    "job",
    "stage",
    "model",
    "n_galaxies",
    "n_cells",
    "mse",
    "mse_lo",
    "mse_hi",
    "rmse",
    "rmse_lo",
    "rmse_hi",
    "mse_mean_predictor",
    "rmse_mean_predictor",
    "F_lo",
    "F_lo_lo",
    "F_lo_hi",
    "F_lo_rmse",
    "F_lo_rmse_lo",
    "F_lo_rmse_hi",
    "F_hi",
    "F_hi_lo",
    "F_hi_hi",
    "F_hi_fixed_set_lo",
    "F_hi_fixed_set_hi",
    "F_hi_rmse",
    "F_hi_rmse_lo",
    "F_hi_rmse_hi",
    "F_hi_set",
    "excess_lo",
    "excess_lo_lo",
    "excess_lo_hi",
    "excess_lo_fixed_set_lo",
    "excess_lo_fixed_set_hi",
    "excess_hi",
    "excess_hi_lo",
    "excess_hi_hi",
    "gap_closed_F_lo",
    "gap_closed_F_lo_lo",
    "gap_closed_F_lo_hi",
    "gap_closed_F_hi",
    "gap_closed_F_hi_lo",
    "gap_closed_F_hi_hi",
    "gap_closed_F_hi_fixed_set_lo",
    "gap_closed_F_hi_fixed_set_hi",
    "bias2",
    "bias2_lo",
    "bias2_hi",
    "scale2",
    "scale2_lo",
    "scale2_hi",
    "unexplained",
    "unexplained_lo",
    "unexplained_hi",
    "F_hi_per_answer",
    "rest_F_lo",
    "rest_F_hi",
    "bias2_share",
    "scale2_share",
    "unexplained_share",
    "n_resamples",
    "seed",
    "note",
    *lc.METADATA_COLUMNS,
]

QUESTION_BY_KIND_COLUMNS: list[str] = [
    "rung",
    "kind",
    "validation_set",
    "job",
    "stage",
    "model",
    "ref_rung",
    "ref_job",
    "ref_stage",
    "first_question_majority",
    "first_question_label",
    "question",
    "n_galaxies",
    "n_cells",
    "rmse",
    "rmse_lo",
    "rmse_hi",
    "ref_rmse",
    "delta",
    "delta_lo",
    "delta_hi",
    "share_galaxies_lower_error",
    "share_resamples_below_zero",
    "verdict",
    "n_resamples",
    "seed",
    "note",
    *lc.METADATA_COLUMNS,
]

EXAMPLES_QUESTIONS_COLUMNS: list[str] = [
    "rung",
    "kind",
    "validation_set",
    "job",
    "stage",
    "model",
    "ref_rung",
    "ref_job",
    "ref_stage",
    "direction",
    "rank",
    "galaxy_id",
    "n_volunteers",
    "first_question_majority",
    "question",
    "answer",
    "question_votes",
    "is_scored",
    "vol_fraction",
    "pred_rep",
    "pred_2018",
    "sq_error_rep",
    "sq_error_2018",
    "sq_error_diff",
    "pred_rep_unparsed",
    "note",
    *lc.METADATA_COLUMNS,
]

THROUGHPUT_COLUMNS: list[str] = [
    "rung",
    "kind",
    "job",
    "model",
    "stage",
    "variant",
    "validation_set",
    "is_representative",
    "is_rung_representative",
    "is_kind_representative",
    "framework",
    "parameters",
    "trainable_parameters",
    "train_seconds",
    "run_train_seconds",
    "steps",
    "images_seen",
    "images_seen_gz2",
    "training_split_rows",
    "passes_over_gz2_train",
    "passes_over_training_split",
    "images_per_second",
    "test_rmse",
    "collapsed_to_constant",
    "note",
    "source",
    *lc.METADATA_COLUMNS,
]


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _ci(draws: np.ndarray) -> tuple[float, float]:
    return ld._ci(draws)


def pair_verdict(delta_lo: float, delta_hi: float) -> str:
    """The verdict on a - b. The runs count as separated if the interval excludes zero."""
    if not (math.isfinite(delta_lo) and math.isfinite(delta_hi)):
        return "not separated"
    if delta_hi < 0.0:
        return "first better"
    if delta_lo > 0.0:
        return "second better"
    return "not separated"


def unique_representatives(reps: list[dict]) -> tuple[list[dict], dict[tuple[str, str], list[str]]]:
    """Drop repeated ``(job, stage)`` entries and list the rung/kind groups each one stands for."""
    unique: list[dict] = []
    groups_by_key: dict[tuple[str, str], list[str]] = {}
    for rep in reps:
        k = (rep["job"], rep["stage"])
        grp = f"{rep['rung']}/{rep['kind']}"
        if k not in groups_by_key:
            groups_by_key[k] = [grp]
            unique.append(rep)
        elif grp not in groups_by_key[k]:
            groups_by_key[k].append(grp)
    return unique, groups_by_key


def _selection_profile(rep: dict, results: Path | None = None) -> dict:
    job, stage = rep["job"], rep["stage"]
    vset = rep["validation_set"]
    member = rep.get("member") or {}
    posthoc = member.get("row_decided_after_test_scores_seen") == "yes"
    collapsed = member.get("collapsed_to_constant") is True

    framework = ""
    if results is not None:
        info = _read_json(results / "jobs" / job / "job.json") or {}
        kind_str = str(info.get("kind") or "")
        if "Keras" in str(info.get("framework") or "") or job in (
            "cnn-search",
            "cnn-search-repeat",
            "cnn-search-dspy",
            "tf-search",
            "tf-search-repeat",
            "tf-search-dspy",
            "enc-dinov3",
            "enc-siglip2",
        ):
            framework = "Keras 3 on JAX" if job != "baseline" else "Keras 3 on PyTorch"
        elif kind_str == approaches.MODEL_KIND:
            framework = "PyTorch (transformers, PEFT)"

    if vset == lc.VAL_300:
        if stage == "p":
            sel = "val300_program_search"
        else:
            sel = "val300_first_comparison"
    elif vset == lc.VAL_POOL:
        if stage == "t":
            sel = "valpool_variant_b_second300_gepa"
        elif job.endswith("-repeat") and stage.endswith("_bestval_kept"):
            sel = "valpool_bestval24_second_search"
        elif stage.endswith("_bestval_kept"):
            sel = "valpool_bestval24_rerun"
        else:
            sel = "valpool_other"
    else:
        sel = f"other:{vset}"

    return {
        "key": (job, stage),
        "validation_set": vset,
        "selection": sel,
        "posthoc": posthoc,
        "collapsed": collapsed,
        "framework": framework,
    }


def fair_comparison_assessment(
    rep_a: dict,
    rep_b: dict,
    results: Path | None = None,
) -> tuple[str, list[str]]:
    """Return ``(fair_comparison, caveats)``, the same for both orders of the pair. ``yes`` means the same validation
    set and the same kind of selection, otherwise the text names the difference."""
    pa = _selection_profile(rep_a, results=results)
    pb = _selection_profile(rep_b, results=results)

    # fixed order, so the reason does not depend on which run comes first
    pair_ordered = sorted(
        (pa, pb),
        key=lambda p: (lc._validation_set_order(p["validation_set"]), p["key"][0], p["key"][1]),
    )
    p0, p1 = pair_ordered
    k_pair = {pa["key"], pb["key"]}

    caveats: list[str] = []
    if pa["framework"] and pb["framework"] and pa["framework"] != pb["framework"]:
        fws = sorted({pa["framework"], pb["framework"]})
        caveats.append(f"different frameworks ({fws[0]} vs {fws[1]})")
    for p in pair_ordered:
        if p["selection"] == "val300_program_search":
            msg = f"{p['key'][0]}/{p['key'][1]} (variant A) was decided after earlier test scores were seen"
            if p["collapsed"]:
                msg += " and collapsed to a constant answer"
            caveats.append(msg)
        elif p["collapsed"]:
            caveats.append(f"{p['key'][0]}/{p['key'][1]} collapsed to a constant answer")

    if pa["validation_set"] == pb["validation_set"] == lc.VAL_300:
        # neither had a rerun with checkpoint selection on the validation pool
        return "yes", caveats

    if pa["validation_set"] != pb["validation_set"]:
        # p0 is on the 300, p1 on the pool
        if k_pair == {("enc-siglip2", "f"), ("enc-dinov3", "f_bestval_kept")}:
            return (
                "different validation sets (300 vs 2,000); enc-dinov3 received a post-hoc second 2-hour rerun "
                "with 24 5-minute checkpoint readings after its first final scored 0.1936, while enc-siglip2 "
                "was trained once",
                caveats,
            )
        name1 = f"{p1['key'][0]}/{p1['key'][1]}"
        if p1["selection"] == "valpool_bestval24_second_search":
            return (
                f"different validation sets (300 vs 2,000); {name1} used a post-hoc second 20-candidate search "
                "draw and 24 5-minute checkpoint readings on the 2,000-galaxy pool",
                caveats,
            )
        if p1["selection"] == "valpool_bestval24_rerun":
            return (
                f"different validation sets (300 vs 2,000); {name1} used a post-hoc second 2-hour rerun with "
                "24 5-minute checkpoint readings on the 2,000-galaxy pool",
                caveats,
            )
        if p1["selection"] == "valpool_variant_b_second300_gepa":
            return (
                f"different validation sets (300 vs 2,000); {name1} (variant B) used post-hoc 5-reading "
                "checkpoint selection on the second 300 validation galaxies plus GEPA and final reading on "
                "the 2,000-galaxy pool",
                caveats,
            )
        return (
            f"different validation sets ({p0['validation_set']} vs {p1['validation_set']})",
            caveats,
        )

    # both on the 2,000-galaxy pool
    sels = {p0["selection"], p1["selection"]}
    if sels == {"valpool_bestval24_second_search", "valpool_bestval24_rerun"}:
        return (
            "same 2,000-galaxy pool and 24-reading checkpoint selection, but cnn-search-repeat drew a second "
            "20-candidate search (chosen among 32 pool rows across 6 searches) while enc-dinov3 reran its "
            "first search winner once (enc-siglip2 was not rerun)",
            caveats,
        )
    if sels == {"valpool_bestval24_second_search", "valpool_variant_b_second300_gepa"}:
        return (
            "same 2,000-galaxy pool for final reading, but different selection: 24 5-minute pool readings "
            "after a second 20-candidate search draw vs 5 readings on the second 300 validation galaxies "
            "plus GEPA (variant B)",
            caveats,
        )
    if sels == {"valpool_bestval24_rerun", "valpool_variant_b_second300_gepa"}:
        return (
            "same 2,000-galaxy pool for final reading, but different selection: 24 5-minute pool readings "
            "on a post-hoc rerun vs 5 readings on the second 300 validation galaxies plus GEPA (variant B)",
            caveats,
        )
    if pa["selection"] == pb["selection"]:
        return "yes", caveats
    return f"different selection kinds ({p0['selection']} vs {p1['selection']})", caveats


def load_representative_detail_bundle(
    reps: list[dict],
    labels: tuple[list[str], np.ndarray, np.ndarray],
    results: Path | None = None,
) -> dict[tuple[str, str], dict]:
    """Errors and filled predictions of each unique set, checked against the scorer."""
    _, targets, votes = labels
    cache: dict[tuple[str, str], dict] = {}
    for rep in reps:
        key = (rep["job"], rep["stage"])
        if key in cache:
            continue
        recorded = (rep.get("member") or {}).get("test_rmse")
        pred, file_rmse = lc.load_verified_predictions(
            rep["job"], rep["stage"], recorded_rmse=recorded, labels=labels, results=results
        )
        err = lc.per_galaxy_errors_from_arrays(pred, targets, votes)
        if abs(err["rmse"] - file_rmse) > lc.EXACT:
            raise AssertionError(f"{rep['job']}/{rep['stage']}: per-galaxy RMSE differs from frozen scorer")
        cells = err["cells"]
        if (cells <= 0).any():
            raise AssertionError(f"{rep['job']}/{rep['stage']}: galaxy with zero scored cells")
        per_gal = err["sq"] / cells
        pooled_mse = float(np.sum(cells * per_gal) / np.sum(cells))
        if abs(pooled_mse - file_rmse * file_rmse) > lc.EXACT:
            raise AssertionError(f"{rep['job']}/{rep['stage']}: pooled MSE differs from frozen scorer RMSE^2")
        p_filled, _, _, _ = lc.scored_cells(pred, targets, votes)
        raw_unparsed = ~np.isfinite(np.asarray(pred, dtype=np.float64))
        cache[key] = {
            "sq": err["sq"],
            "cells": cells,
            "per_gal": per_gal,
            "pooled_mse": pooled_mse,
            "rmse": file_rmse,
            "recorded_rmse": recorded,
            "per_question": err["per_question"],
            "rmse_per_question": err["rmse_per_question"],
            "pred_filled": p_filled,
            "unparsed": raw_unparsed,
        }
    return cache


# ladder_kind_by_votes.csv

def build_kind_by_votes_rows(
    reps: list[dict],
    bundle: dict[tuple[str, str], dict],
    targets: np.ndarray,
    votes: np.ndarray,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
) -> list[dict]:
    ref_2018 = ld._find_2018_representative(reps)
    ref_key = (ref_2018["job"], ref_2018["stage"])
    ref_err = bundle[ref_key]["per_gal"]
    unique_keys = list(dict.fromkeys((r["job"], r["stage"]) for r in reps))

    groups, _ = ld._galaxy_groups(targets, votes)
    vote_groups = [(g, lbl, m) for sb, g, lbl, m, _ in groups if sb == "vote_count_bin"]
    kind_groups = [(g, lbl, m) for sb, g, lbl, m, _ in groups if sb == "first_question_majority"]

    sl0 = ld._first_question_slice()
    y0 = np.asarray(targets[:, sl0], dtype=np.float64)
    tied_q0 = (y0 == y0.max(axis=1, keepdims=True)).sum(axis=1) > 1

    cells_spec: list[tuple[str, str, str, str, np.ndarray, int]] = []
    empty_cells: list[str] = []
    for kg, klbl, km in kind_groups:
        for vg, vlbl, vm in vote_groups:
            mask = km & vm
            if not mask.any():
                empty_cells.append(f"({kg}, {vg})")
                continue
            n_ties = int((mask & tied_q0).sum())
            cells_spec.append((kg, klbl, vg, vlbl, mask, n_ties))

    if sum(int(m.sum()) for _, _, _, _, m, _ in cells_spec) != len(targets):
        raise AssertionError("kind x vote_count_bin cells do not partition all test galaxies")

    num_cols: list[np.ndarray] = []
    den_cols: list[np.ndarray] = []
    col_map: dict[tuple[int, tuple[str, str], str], int] = {}

    for c_idx, (_, _, _, _, mask, _) in enumerate(cells_spec):
        m_f = mask.astype(np.float64)
        for k in unique_keys:
            b = bundle[k]
            e = b["per_gal"]
            sq = b["sq"]
            cells = b["cells"]

            col_map[(c_idx, k, "mean")] = len(num_cols)
            num_cols.append(np.where(mask, e, 0.0))
            den_cols.append(m_f)

            col_map[(c_idx, k, "delta")] = len(num_cols)
            num_cols.append(np.where(mask, e - ref_err, 0.0))
            den_cols.append(m_f)

            col_map[(c_idx, k, "mse")] = len(num_cols)
            num_cols.append(np.where(mask, sq, 0.0))
            den_cols.append(np.where(mask, cells, 0.0))

    num_mat = np.stack(num_cols, axis=1)
    den_mat = np.stack(den_cols, axis=1)
    pts, boot, n_undrawn = ld.bootstrap_weighted_mean_matrix(num_mat, den_mat, n=n_resamples, seed=seed)

    empty_note = f"; empty cross-tab cells omitted: {', '.join(empty_cells)}" if empty_cells else ""
    meta = lc.metadata()
    rows: list[dict] = []
    for c_idx, (kg, klbl, vg, vlbl, mask, n_ties) in enumerate(cells_spec):
        n_gal_c = int(mask.sum())
        c_ref_mse = col_map[(c_idx, ref_key, "mse")]
        ref_rmse_pt = math.sqrt(max(float(pts[c_ref_mse]), 0.0))
        ref_rmse_boot = np.sqrt(np.maximum(boot[:, c_ref_mse], 0.0))

        base_note = (
            "bins and first-question majority classes match ladder_by_galaxy_kind.csv "
            "(ties on smooth-or-featured assigned to first-listed answer)"
            + (f"; includes {n_ties} exact tie(s) on smooth-or-featured" if n_ties else "")
            + empty_note
        )
        for rep in reps:
            k = (rep["job"], rep["stage"])
            b = bundle[k]
            n_cells_c = int(round(float(b["cells"][mask].sum())))

            c_mean = col_map[(c_idx, k, "mean")]
            mean_pt = float(pts[c_mean])
            mean_lo, mean_hi = _ci(boot[:, c_mean])

            c_delta = col_map[(c_idx, k, "delta")]
            c_mse = col_map[(c_idx, k, "mse")]
            mse_pt = float(pts[c_mse])
            mse_lo, mse_hi = _ci(boot[:, c_mse])
            rmse_pt = math.sqrt(max(mse_pt, 0.0))
            rmse_boot = np.sqrt(np.maximum(boot[:, c_mse], 0.0))
            rmse_lo, rmse_hi = _ci(rmse_boot)

            if k == ref_key:
                delta_pt = delta_lo = delta_hi = 0.0
                drmse_pt = drmse_lo = drmse_hi = 0.0
            else:
                delta_pt = float(pts[c_delta])
                delta_lo, delta_hi = _ci(boot[:, c_delta])
                drmse_pt = float(rmse_pt - ref_rmse_pt)
                drmse_lo, drmse_hi = _ci(rmse_boot - ref_rmse_boot)

            undrawn = int(n_undrawn[c_mean])
            note_parts = [base_note]
            if undrawn > 0:
                note_parts.append(
                    f"{undrawn} of {n_resamples} resamples draw none of this cell's galaxies "
                    "and are left out of its interval (conditional on the cell being drawn)"
                )
            if n_gal_c == 1:
                note_parts.append("single galaxy in cell: interval has zero width")
            rows.append(
                {
                    "rung": rep["rung"],
                    "kind": rep["kind"],
                    "validation_set": rep["validation_set"],
                    "job": rep["job"],
                    "stage": rep["stage"],
                    "model": rep["model"],
                    "first_question_majority": kg,
                    "first_question_label": klbl,
                    "vote_count_bin": vg,
                    "vote_count_label": vlbl,
                    "n_galaxies": n_gal_c,
                    "n_cells": n_cells_c,
                    "mean_cells_per_galaxy": n_cells_c / n_gal_c,
                    "mean_per_galaxy_error": mean_pt,
                    "mean_per_galaxy_error_lo": mean_lo,
                    "mean_per_galaxy_error_hi": mean_hi,
                    "delta_vs_2018": delta_pt,
                    "delta_vs_2018_lo": delta_lo,
                    "delta_vs_2018_hi": delta_hi,
                    "pooled_mse": mse_pt,
                    "pooled_mse_lo": mse_lo,
                    "pooled_mse_hi": mse_hi,
                    "pooled_rmse": rmse_pt,
                    "pooled_rmse_lo": rmse_lo,
                    "pooled_rmse_hi": rmse_hi,
                    "delta_pooled_rmse_vs_2018": drmse_pt,
                    "delta_pooled_rmse_vs_2018_lo": drmse_lo,
                    "delta_pooled_rmse_vs_2018_hi": drmse_hi,
                    "n_resamples": n_resamples,
                    "seed": seed,
                    "note": "; ".join(note_parts),
                    **meta,
                }
            )
    return rows


# ladder_pairs.csv

def compare_representative_pair(
    rep_a: dict,
    rep_b: dict,
    err_a: dict,
    err_b: dict,
    boot_a: np.ndarray,
    boot_b: np.ndarray,
    groups_by_key: dict[tuple[str, str], list[str]] | None = None,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
    results: Path | None = None,
) -> dict:
    """One row of ``ladder_pairs.csv``. ``boot_a`` and ``boot_b`` are RMSE draws on the same resamples."""
    if not np.array_equal(err_a["cells"], err_b["cells"]):
        raise AssertionError(f"scored cells differ between {rep_a['job']}/{rep_a['stage']} and {rep_b['job']}/{rep_b['stage']}")

    ka = (rep_a["job"], rep_a["stage"])
    kb = (rep_b["job"], rep_b["stage"])
    cells = err_a["cells"]
    n_gal = int(len(cells))
    n_cells = int(round(float(cells.sum())))
    rmse_a = float(err_a["rmse"])
    rmse_b = float(err_b["rmse"])

    if ka == kb:
        delta = delta_lo = delta_hi = 0.0
        share_first = 0.5
        share_below = 0.0
        v = "not separated"
    else:
        delta = float(rmse_a - rmse_b)
        deltas = boot_a - boot_b
        finite = deltas[np.isfinite(deltas)]
        delta_lo, delta_hi = _ci(finite)
        share_below = float(np.mean(finite < 0.0)) if len(finite) else float("nan")
        ea, eb = err_a["per_gal"], err_b["per_gal"]
        share_first = float(np.mean(np.where(ea < eb, 1.0, np.where(ea == eb, 0.5, 0.0))))
        v = pair_verdict(delta_lo, delta_hi)

    fair, caveats = fair_comparison_assessment(rep_a, rep_b, results=results)
    notes: list[str] = []
    if groups_by_key:
        for side, rep in (("a", rep_a), ("b", rep_b)):
            grps = groups_by_key.get((rep["job"], rep["stage"])) or []
            if len(grps) > 1:
                notes.append(f"set {side} ({rep['job']}/{rep['stage']}) represents {', '.join(grps)}")
    notes.extend(caveats)
    notes.append(
        "delta = rmse_a - rmse_b (negative favours first); ties count as 0.5 toward share_first_lower; "
        "intervals cover test-galaxy sampling only (not training-seed or search-draw variance)"
    )

    return {
        "rung_a": rep_a["rung"],
        "kind_a": rep_a["kind"],
        "validation_set_a": rep_a["validation_set"],
        "job_a": rep_a["job"],
        "stage_a": rep_a["stage"],
        "model_a": rep_a["model"],
        "rung_b": rep_b["rung"],
        "kind_b": rep_b["kind"],
        "validation_set_b": rep_b["validation_set"],
        "job_b": rep_b["job"],
        "stage_b": rep_b["stage"],
        "model_b": rep_b["model"],
        "n_galaxies": n_gal,
        "n_cells": n_cells,
        "rmse_a": rmse_a,
        "rmse_b": rmse_b,
        "delta": delta,
        "delta_lo": delta_lo,
        "delta_hi": delta_hi,
        "share_first_lower": share_first,
        "share_resamples_below_zero": share_below,
        "verdict": v,
        "fair_comparison": fair,
        "n_resamples": n_resamples,
        "seed": seed,
        "note": "; ".join(notes),
        **lc.metadata(),
    }


def build_pairs_rows(
    reps: list[dict],
    bundle: dict[tuple[str, str], dict],
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
    results: Path | None = None,
) -> list[dict]:
    unique, groups_by_key = unique_representatives(reps)
    keys = [(r["job"], r["stage"]) for r in unique]
    cells = bundle[keys[0]]["cells"]
    for k in keys[1:]:
        if not np.array_equal(bundle[k]["cells"], cells):
            raise AssertionError(f"scored cells differ for {k}")

    sq_stack = np.stack([bundle[k]["sq"] for k in keys], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_all = lc.resampled_rmse(sq_stack, cells, n=n_resamples, seed=seed)

    rows: list[dict] = []
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            rows.append(
                compare_representative_pair(
                    unique[i],
                    unique[j],
                    bundle[keys[i]],
                    bundle[keys[j]],
                    boot_all[i],
                    boot_all[j],
                    groups_by_key=groups_by_key,
                    n_resamples=n_resamples,
                    seed=seed,
                    results=results,
                )
            )
    return rows


# ladder_decomposition.csv

def _verify_against_earlier_tables(rows: list[dict], results: Path) -> None:
    """Compare the point values with ``noise_floor_by_model.csv`` and ``error_decomposition.csv`` to 1e-9. Their
    intervals come from fewer resamples and are not compared."""
    nfbm_path = results / "tables" / "noise_floor_by_model.csv"
    ed_path = results / "tables" / "error_decomposition.csv"
    nfbm = (
        {r["set"]: r for r in _read_csv(nfbm_path) if r["split"] == "full test split"}
        if nfbm_path.exists()
        else {}
    )
    ed = (
        {
            r["set"]: r
            for r in _read_csv(ed_path)
            if r["split"] == "full test split" and r["level"] == "all answers"
        }
        if ed_path.exists()
        else {}
    )

    mismatches: list[str] = []
    for row in rows:
        set_name = f"{row['job']}/{row['stage']}"
        if set_name in nfbm:
            prev = nfbm[set_name]
            if row["F_hi_set"] != prev["F_hi_set"]:
                mismatches.append(f"{set_name} F_hi_set: got {row['F_hi_set']!r}, earlier {prev['F_hi_set']!r}")
            for col_here, col_prev in (
                ("mse", "mse_C"),
                ("rmse", "rmse_C"),
                ("mse_mean_predictor", "mse_mean_predictor"),
                ("F_lo", "F_lo"),
                ("F_hi", "F_hi"),
                ("excess_lo", "excess_lo"),
                ("excess_hi", "excess_hi"),
                ("gap_closed_F_lo", "gap_closed_F_lo"),
                ("gap_closed_F_hi", "gap_closed_F_hi"),
            ):
                got = float(row[col_here])
                exp = float(prev[col_prev])
                if not abs(got - exp) <= analyses.TOL * max(1.0, abs(got), abs(exp)):
                    mismatches.append(
                        f"{set_name} noise_floor_by_model.{col_prev}: got {got!r}, earlier {exp!r} "
                        f"(diff {abs(got - exp):.3e})"
                    )
        if set_name in ed:
            prev2 = ed[set_name]
            for col_here, col_prev in (
                ("mse", "mse"),
                ("bias2", "bias2"),
                ("scale2", "scale2"),
                ("unexplained", "unexplained"),
                ("F_lo", "F_lo"),
                ("F_hi_per_answer", "F_hi"),
                ("rest_F_lo", "rest_F_lo"),
                ("rest_F_hi", "rest_F_hi"),
            ):
                got = float(row[col_here])
                exp = float(prev2[col_prev])
                if not abs(got - exp) <= analyses.TOL * max(1.0, abs(got), abs(exp)):
                    mismatches.append(
                        f"{set_name} error_decomposition.{col_prev}: got {got!r}, earlier {exp!r} "
                        f"(diff {abs(got - exp):.3e})"
                    )
    if mismatches:
        raise AssertionError(
            "ladder_decomposition.csv disagrees with earlier analysis tables beyond 1e-9:\n  "
            + "\n  ".join(mismatches)
        )


def build_decomposition_rows(
    reps: list[dict],
    all_sets: list[analyses.Set],
    lab: analyses.Labels,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
    results: Path | None = None,
    verify_earlier: bool = True,
) -> list[dict]:
    """Noise floor, gap closed and MSE split as defined in ``search/analyses.py`` (A1 and A2), with 10,000 resamples."""
    N = len(lab.ids)
    asked = lab.asked
    y0 = np.where(asked, lab.y, 0.0)
    est = analyses.floor_cells(lab)
    c_mask = analyses.stratum_mask(lab, 1, analyses.INF)
    c1_mask = analyses.stratum_mask(lab, 1, 1)

    sets_by_name = {s.name: s for s in all_sets}
    mean_name = "/".join(analyses.MEAN_PREDICTOR)
    if mean_name not in sets_by_name:
        raise AssertionError(f"mean predictor {mean_name!r} missing from analyses.sets_for")
    mean_set = sets_by_name[mean_name]

    unique_keys = list(dict.fromkeys((r["job"], r["stage"]) for r in reps))
    unique_names = [f"{j}/{s}" for j, s in unique_keys]
    for name in unique_names:
        if name not in sets_by_name:
            raise AssertionError(f"representative {name!r} missing from analyses.sets_for")

    # A1: per-galaxy sums. c holds the cells with at least one vote, c1 those with a single vote.
    cnt_c_gal = c_mask.sum(axis=1).astype(np.float64)
    cnt_c1_gal = c1_mask.sum(axis=1).astype(np.float64)
    flo_c_gal = (est * c_mask).sum(axis=1).astype(np.float64)

    tot_cnt = float(cnt_c_gal.sum())
    c1_cnt = float(cnt_c1_gal.sum())
    flo_p = float(flo_c_gal.sum() / tot_cnt)

    se_c1_all_gal = np.stack(
        [(analyses.squared_errors(s, lab) * c1_mask).sum(axis=1) for s in all_sets],
        axis=1,
    )
    se_c1_totals = se_c1_all_gal.sum(axis=0)
    has_c1 = c1_cnt > 0.0
    if has_c1:
        mse_c1_all = se_c1_totals / c1_cnt
        k_min = int(np.argmin(mse_c1_all))
        mset = all_sets[k_min].name
        mmin = float(mse_c1_all[k_min])
        fhi_p = flo_p + (c1_cnt / tot_cnt) * mmin
    else:
        k_min = -1
        mset = "(no n = 1 cells: F_hi = F_lo)"
        fhi_p = flo_p

    mean_se_gal = (analyses.squared_errors(mean_set, lab) * c_mask).sum(axis=1)
    mp = float(mean_se_gal.sum() / tot_cnt)
    analyses.check_scorer(mean_set, lab, mp)

    # A2: per-answer terms, with the centred formulas of analyses.a2
    n_a = asked.sum(axis=0).astype(np.float64)
    N_all = float(n_a.sum())
    w_a = n_a / N_all
    f_lo_a = np.where(n_a > 0, est.sum(axis=0) / np.maximum(n_a, 1.0), 0.0)
    c1_a = c1_mask.sum(axis=0).astype(np.float64)
    se_c1_a = np.stack([np.where(c1_mask, (s.f - y0) ** 2, 0.0).sum(axis=0) for s in all_sets], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        min_c1_a = np.min(se_c1_a, axis=0) / c1_a
    f_hi_a = f_lo_a + np.where(c1_a > 0, c1_a / np.maximum(n_a, 1.0) * np.nan_to_num(min_c1_a), 0.0)
    f_lo_a2 = float((w_a * f_lo_a).sum())
    f_hi_a2 = float((w_a * f_hi_a).sum())
    analyses.close(flo_p, f_lo_a2, "F_lo pooled vs per-answer weighted")

    rep_se_gal: dict[str, np.ndarray] = {}
    rep_point: dict[str, dict] = {}
    rep_centred: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in unique_names:
        s = sets_by_name[name]
        f = s.f
        se_gal = (analyses.squared_errors(s, lab) * c_mask).sum(axis=1)
        p_mse = float(se_gal.sum() / tot_cnt)
        analyses.check_scorer(s, lab, p_mse)
        rep_se_gal[name] = se_gal

        terms = {}
        for a in range(30):
            m = asked[:, a]
            fa, ya = f[m, a], lab.y[m, a]
            flat_a = bool(np.ptp(fa) == 0.0)
            mf, my = fa.mean(), ya.mean()
            vf, vy = ((fa - mf) ** 2).mean(), ((ya - my) ** 2).mean()
            cov = ((fa - mf) * (ya - my)).mean()
            b2, sc2, un, _ = (float(x) for x in analyses.decompose(mf, my, vf, vy, cov, flat_a))
            mse_a = float(((fa - ya) ** 2).mean())
            analyses.close(b2 + sc2 + un, mse_a, f"{name} answer {a}: decomposition")
            terms[a] = dict(mse=mse_a, bias2=b2, scale2=sc2, unexplained=un, flat=flat_a, mean_f=float(mf))

        b2_p = float(sum(w_a[a] * terms[a]["bias2"] for a in range(30)))
        sc2_p = float(sum(w_a[a] * terms[a]["scale2"] for a in range(30)))
        un_p = float(sum(w_a[a] * terms[a]["unexplained"] for a in range(30)))
        mse_a2 = float(sum(w_a[a] * terms[a]["mse"] for a in range(30)))
        analyses.close(b2_p + sc2_p + un_p, mse_a2, f"{name} all answers: decomposition")
        analyses.close(mse_a2, p_mse, f"{name}: A1 vs A2 MSE")

        flat_vec = np.array([terms[a]["flat"] for a in range(30)], dtype=bool)
        mf0 = np.array(
            [f[asked[:, a], a][0] if terms[a]["flat"] else terms[a]["mean_f"] for a in range(30)],
            dtype=np.float64,
        )
        u_mat = np.where(asked, f - mf0[None, :], 0.0)
        uu_mat = u_mat * u_mat
        uy_mat = u_mat * y0
        rep_centred[name] = (mf0, flat_vec, u_mat, uu_mat, uy_mat)
        rep_point[name] = {
            "mse": p_mse,
            "rmse": math.sqrt(max(p_mse, 0.0)),
            "bias2": b2_p,
            "scale2": sc2_p,
            "unexplained": un_p,
            "rest_F_lo": un_p - f_lo_a2,
            "rest_F_hi": un_p - f_hi_a2,
        }

    # An answer can only be constant in a resample if this many galaxies are undrawn. Below that the slow
    # constant_in_resample is skipped.
    min_outside_mode: dict[str, np.ndarray] = {}
    for name in unique_names:
        f = sets_by_name[name].f
        flat_vec = rep_centred[name][1]
        thresholds = np.full(30, N + 1, dtype=np.int64)
        for a in np.where(~flat_vec)[0]:
            m = asked[:, a]
            _, cnts = np.unique(f[m, a], return_counts=True)
            thresholds[a] = int(m.sum()) - int(cnts.max())
        min_outside_mode[name] = thresholds

    # bootstrap in chunks, with the same draws as the other ladder tables
    asked_f = asked.astype(np.float64)
    y0_sq = y0 * y0
    rep_se_stack = np.stack([rep_se_gal[name] for name in unique_names], axis=1)

    flo_b = np.empty(n_resamples, dtype=np.float64)
    fhi_a_b = np.empty(n_resamples, dtype=np.float64)
    fhi_b_b = np.empty(n_resamples, dtype=np.float64)
    mp_b = np.empty(n_resamples, dtype=np.float64)
    rep_mse_b = np.empty((n_resamples, len(unique_names)), dtype=np.float64)
    rep_b2_b = np.empty((n_resamples, len(unique_names)), dtype=np.float64)
    rep_sc2_b = np.empty((n_resamples, len(unique_names)), dtype=np.float64)
    rep_un_b = np.empty((n_resamples, len(unique_names)), dtype=np.float64)
    const_resamples = {name: 0 for name in unique_names}
    left_out_resamples = {name: 0 for name in unique_names}

    rng = np.random.default_rng(seed)
    chunk = analysis.CHUNK
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        idx = rng.integers(0, N, size=(m, N))
        w = np.bincount(
            (idx + (np.arange(m) * N)[:, None]).ravel(), minlength=m * N
        ).reshape(m, N).astype(np.float64)
        sl_b = slice(start, start + m)

        cnt_c_ch = w @ cnt_c_gal
        cnt_c1_ch = w @ cnt_c1_gal
        flo_ch = analyses.ratio(w @ flo_c_gal, cnt_c_ch)
        flo_b[sl_b] = flo_ch

        if has_c1:
            boot_c1_ch = analyses.ratio(w @ se_c1_all_gal, cnt_c1_ch[:, None])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                min_a_ch = np.nanmin(boot_c1_ch, axis=1)
            min_b_ch = boot_c1_ch[:, k_min]
            share1_ch = analyses.ratio(cnt_c1_ch, cnt_c_ch)
            fhi_a_b[sl_b] = flo_ch + share1_ch * min_a_ch
            fhi_b_b[sl_b] = flo_ch + share1_ch * min_b_ch
        else:
            fhi_a_b[sl_b] = flo_ch
            fhi_b_b[sl_b] = flo_ch

        mp_b[sl_b] = analyses.ratio(w @ mean_se_gal, cnt_c_ch)
        rep_mse_b[sl_b] = analyses.ratio(w @ rep_se_stack, cnt_c_ch[:, None])

        nb_ch = w @ asked_f
        syb_ch = w @ y0
        syyb_ch = w @ y0_sq
        wb_ch = analyses.ratio(nb_ch, nb_ch.sum(axis=1, keepdims=True))
        undrawn_ch = (w == 0).astype(np.float64) @ asked_f
        undrawn_max = undrawn_ch.max(axis=0)

        for r_idx, name in enumerate(unique_names):
            mf0, flat_vec, u_mat, uu_mat, uy_mat = rep_centred[name]
            sub_ch = w @ u_mat
            suub_ch = w @ uu_mat
            suyb_ch = w @ uy_mat
            mub_ch, myb_ch, vfb_ch, vyb_ch, covb_ch = analyses.moments(
                sub_ch, suub_ch, suyb_ch, syb_ch, syyb_ch, nb_ch
            )
            mfb_ch = mf0[None, :] + mub_ch
            b2_ch, sc2_ch, un_ch, _ = analyses.decompose(
                mfb_ch, myb_ch, vfb_ch, vyb_ch, covb_ch, flat_vec[None, :]
            )
            b2_w = (wb_ch * b2_ch).sum(axis=1)
            sc2_w = (wb_ch * sc2_ch).sum(axis=1)
            un_w = (wb_ch * un_ch).sum(axis=1)
            rep_b2_b[sl_b, r_idx] = b2_w
            rep_sc2_b[sl_b, r_idx] = sc2_w
            rep_un_b[sl_b, r_idx] = un_w

            bad = ~np.isfinite(sc2_w) | ~np.isfinite(un_w)
            if (undrawn_max >= min_outside_mode[name]).any() or bad.any():
                const_ch = analyses.constant_in_resample(w, undrawn_ch, sets_by_name[name].f, asked, flat_vec)
                const_any = const_ch.any(axis=1)
                if (bad & ~const_any).any():
                    raise AssertionError(
                        f"{name}: non-finite resampled decomposition term outside constant-in-resample draws"
                    )
                const_resamples[name] += int(const_any.sum())
                left_out_resamples[name] += int(bad.sum())

    # one summary per unique set, repeated below for every representative entry that uses it
    flo_lo, flo_hi = _ci(flo_b)
    flo_rmse = math.sqrt(max(flo_p, 0.0))
    flo_rmse_lo, flo_rmse_hi = _ci(np.sqrt(np.maximum(flo_b, 0.0)))
    fhi_lo, fhi_hi = _ci(fhi_a_b)
    fhi_fix_lo, fhi_fix_hi = _ci(fhi_b_b)
    fhi_rmse = math.sqrt(max(fhi_p, 0.0))
    fhi_rmse_lo, fhi_rmse_hi = _ci(np.sqrt(np.maximum(fhi_a_b, 0.0)))
    rmse_mp = math.sqrt(max(mp, 0.0))

    stats_by_name: dict[str, dict] = {}
    for r_idx, name in enumerate(unique_names):
        pt = rep_point[name]
        p = pt["mse"]
        b = rep_mse_b[:, r_idx]
        mse_lo, mse_hi = _ci(b)
        rmse_lo, rmse_hi = _ci(np.sqrt(np.maximum(b, 0.0)))

        ex_lo = math.sqrt(max(p - fhi_p, 0.0))
        ex_lo_lo, ex_lo_hi = _ci(np.sqrt(np.maximum(b - fhi_a_b, 0.0)))
        ex_lo_fix_lo, ex_lo_fix_hi = _ci(np.sqrt(np.maximum(b - fhi_b_b, 0.0)))

        ex_hi = math.sqrt(max(p - flo_p, 0.0))
        ex_hi_lo, ex_hi_hi = _ci(np.sqrt(np.maximum(b - flo_b, 0.0)))

        gap_lo_pt = (mp - p) / (mp - flo_p)
        gap_lo_lo, gap_lo_hi = _ci(analyses.ratio(mp_b - b, mp_b - flo_b))

        gap_hi_pt = (mp - p) / (mp - fhi_p)
        gap_hi_lo, gap_hi_hi = _ci(analyses.ratio(mp_b - b, mp_b - fhi_a_b))
        gap_hi_fix_lo, gap_hi_fix_hi = _ci(analyses.ratio(mp_b - b, mp_b - fhi_b_b))

        b2_lo, b2_hi = _ci(rep_b2_b[:, r_idx])
        sc2_lo, sc2_hi = _ci(rep_sc2_b[:, r_idx])
        un_lo, un_hi = _ci(rep_un_b[:, r_idx])

        note_parts = [
            "recomputed with search/analyses.py definitions on the 10,000-resample default_rng(0) ladder grid; "
            "F_hi uses the pooled minimum MSE on n = 1 cells over all full-test sets (matching noise_floor_by_model.csv); "
            "F_hi_per_answer and rest_F_hi use the per-answer minimum on n = 1 cells (matching error_decomposition.csv); "
            "bias2 + scale2 + unexplained = mse"
        ]
        if const_resamples[name]:
            note_parts.append(
                f"in {const_resamples[name]} of {n_resamples} resamples an answer was constant over drawn galaxies "
                f"({left_out_resamples[name]} left out of scale2/unexplained intervals)"
            )
        stats_by_name[name] = {
            "mse": p,
            "mse_lo": mse_lo,
            "mse_hi": mse_hi,
            "rmse": pt["rmse"],
            "rmse_lo": rmse_lo,
            "rmse_hi": rmse_hi,
            "mse_mean_predictor": mp,
            "rmse_mean_predictor": rmse_mp,
            "F_lo": flo_p,
            "F_lo_lo": flo_lo,
            "F_lo_hi": flo_hi,
            "F_lo_rmse": flo_rmse,
            "F_lo_rmse_lo": flo_rmse_lo,
            "F_lo_rmse_hi": flo_rmse_hi,
            "F_hi": fhi_p,
            "F_hi_lo": fhi_lo,
            "F_hi_hi": fhi_hi,
            "F_hi_fixed_set_lo": fhi_fix_lo,
            "F_hi_fixed_set_hi": fhi_fix_hi,
            "F_hi_rmse": fhi_rmse,
            "F_hi_rmse_lo": fhi_rmse_lo,
            "F_hi_rmse_hi": fhi_rmse_hi,
            "F_hi_set": mset,
            "excess_lo": ex_lo,
            "excess_lo_lo": ex_lo_lo,
            "excess_lo_hi": ex_lo_hi,
            "excess_lo_fixed_set_lo": ex_lo_fix_lo,
            "excess_lo_fixed_set_hi": ex_lo_fix_hi,
            "excess_hi": ex_hi,
            "excess_hi_lo": ex_hi_lo,
            "excess_hi_hi": ex_hi_hi,
            "gap_closed_F_lo": gap_lo_pt,
            "gap_closed_F_lo_lo": gap_lo_lo,
            "gap_closed_F_lo_hi": gap_lo_hi,
            "gap_closed_F_hi": gap_hi_pt,
            "gap_closed_F_hi_lo": gap_hi_lo,
            "gap_closed_F_hi_hi": gap_hi_hi,
            "gap_closed_F_hi_fixed_set_lo": gap_hi_fix_lo,
            "gap_closed_F_hi_fixed_set_hi": gap_hi_fix_hi,
            "bias2": pt["bias2"],
            "bias2_lo": b2_lo,
            "bias2_hi": b2_hi,
            "scale2": pt["scale2"],
            "scale2_lo": sc2_lo,
            "scale2_hi": sc2_hi,
            "unexplained": pt["unexplained"],
            "unexplained_lo": un_lo,
            "unexplained_hi": un_hi,
            "F_hi_per_answer": f_hi_a2,
            "rest_F_lo": pt["rest_F_lo"],
            "rest_F_hi": pt["rest_F_hi"],
            "bias2_share": pt["bias2"] / p if p > 0 else float("nan"),
            "scale2_share": pt["scale2"] / p if p > 0 else float("nan"),
            "unexplained_share": pt["unexplained"] / p if p > 0 else float("nan"),
            "note": "; ".join(note_parts),
        }

    meta = lc.metadata()
    rows: list[dict] = []
    for rep in reps:
        name = f"{rep['job']}/{rep['stage']}"
        rows.append(
            {
                "rung": rep["rung"],
                "kind": rep["kind"],
                "validation_set": rep["validation_set"],
                "job": rep["job"],
                "stage": rep["stage"],
                "model": rep["model"],
                "n_galaxies": N,
                "n_cells": int(round(tot_cnt)),
                **stats_by_name[name],
                "n_resamples": n_resamples,
                "seed": seed,
                **meta,
            }
        )

    if verify_earlier:
        _verify_against_earlier_tables(rows, results or lc.RESULTS)
    return rows


# ladder_question_by_kind.csv

def build_question_by_kind_rows(
    reps: list[dict],
    bundle: dict[tuple[str, str], dict],
    targets: np.ndarray,
    votes: np.ndarray,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
) -> list[dict]:
    ref_2018 = ld._find_2018_representative(reps)
    ref_key = (ref_2018["job"], ref_2018["stage"])
    unique_keys = list(dict.fromkeys((r["job"], r["stage"]) for r in reps))
    key_to_idx = {k: i for i, k in enumerate(unique_keys)}
    ref_idx = key_to_idx[ref_key]

    groups, _ = ld._galaxy_groups(targets, votes)
    kind_masks = {g: (lbl, m) for sb, g, lbl, m, _ in groups if sb == "first_question_majority"}

    sl0 = ld._first_question_slice()
    y0 = np.asarray(targets[:, sl0], dtype=np.float64)
    tied_q0 = (y0 == y0.max(axis=1, keepdims=True)).sum(axis=1) > 1

    # one bootstrap pass for all (kind, question) pairs, same numbers as search.analysis.resampled_rmse
    scope_stats: dict[tuple[str, str], dict] = {}
    scope_keys: list[tuple[str, str]] = []
    n_sets = len(unique_keys)
    size = len(targets)
    for kg in QUESTION_BY_KIND_CLASSES:
        if kg not in kind_masks:
            continue
        klbl, km = kind_masks[kg]
        n_ties = int((km & tied_q0).sum())
        for q in QUESTIONS:
            ref_sq_q, ref_cells_q = bundle[ref_key]["per_question"][q]
            cells_sub = np.where(km, ref_cells_q, 0.0)
            sq_list = []
            rmses = []
            n_cells_q = float(cells_sub.sum())
            for k in unique_keys:
                sq_q, cells_q = bundle[k]["per_question"][q]
                if not np.array_equal(cells_q, ref_cells_q):
                    raise AssertionError(f"{k[0]}/{k[1]} ({kg}, {q}): scored cells differ from reference")
                sq_sub = np.where(km, sq_q, 0.0)
                sq_list.append(sq_sub)
                rmses.append(math.sqrt(float(sq_sub.sum()) / n_cells_q) if n_cells_q > 0 else float("nan"))

            sq_stack = np.stack(sq_list, axis=0)
            scope_keys.append((kg, q))
            scope_stats[(kg, q)] = {
                "label": klbl,
                "n_ties": n_ties,
                "sq": sq_stack,
                "cells": cells_sub,
                "scored_mask": cells_sub > 0.0,
                "n_galaxies": int(np.count_nonzero(cells_sub > 0.0)),
                "n_cells": int(round(n_cells_q)),
                "rmses": rmses,
                "boot": np.empty((n_sets, n_resamples), dtype=np.float64),
                "n_undrawn": 0,
            }

    rng = np.random.default_rng(seed)
    chunk = analysis.CHUNK
    with np.errstate(divide="ignore", invalid="ignore"):
        for start in range(0, n_resamples, chunk):
            m = min(chunk, n_resamples - start)
            idx = rng.integers(0, size, size=(m, size))
            counts = np.bincount(
                (idx + (np.arange(m) * size)[:, None]).ravel(), minlength=m * size
            ).reshape(m, size).astype(np.float64)
            for sk in scope_keys:
                st = scope_stats[sk]
                drawn_cells = counts @ st["cells"]
                sq_s = st["sq"]
                boot_s = st["boot"]
                for row_i in range(n_sets):
                    boot_s[row_i, start:start + m] = np.sqrt((counts @ sq_s[row_i]) / drawn_cells)
    for sk in scope_keys:
        st = scope_stats[sk]
        st["n_undrawn"] = int((~np.isfinite(st["boot"][ref_idx])).sum())

    # the ten questions together must give each kind's pooled RMSE
    for kg in QUESTION_BY_KIND_CLASSES:
        if kg not in kind_masks:
            continue
        _, km = kind_masks[kg]
        for k in unique_keys:
            i = key_to_idx[k]
            tot_c = sum(scope_stats[(kg, q)]["n_cells"] for q in QUESTIONS)
            exp_c = int(round(float(bundle[k]["cells"][km].sum())))
            if tot_c != exp_c:
                raise AssertionError(f"{k[0]}/{k[1]} ({kg}): per-question cell sum {tot_c} != {exp_c}")
            tot_sq = sum(scope_stats[(kg, q)]["n_cells"] * (scope_stats[(kg, q)]["rmses"][i] ** 2) for q in QUESTIONS)
            exp_sq = float(bundle[k]["sq"][km].sum())
            if abs(math.sqrt(tot_sq / tot_c) - math.sqrt(exp_sq / exp_c)) > lc.EXACT:
                raise AssertionError(f"{k[0]}/{k[1]} ({kg}): per-question RMSEs do not rebuild kind pooled RMSE")

    meta = lc.metadata()
    rows: list[dict] = []
    for rep in reps:
        k = (rep["job"], rep["stage"])
        i = key_to_idx[k]
        is_ref = k == ref_key
        for kg in QUESTION_BY_KIND_CLASSES:
            if kg not in kind_masks:
                continue
            for q in QUESTIONS:
                st = scope_stats[(kg, q)]
                rmse_i = st["rmses"][i]
                rmse_lo, rmse_hi = _ci(st["boot"][i])
                rmse_ref = st["rmses"][ref_idx]
                if is_ref:
                    delta = delta_lo = delta_hi = 0.0
                    share_gal = 0.0
                    share_boot = 0.0
                    v = "not separated"
                else:
                    delta = float(rmse_i - rmse_ref)
                    deltas = st["boot"][i] - st["boot"][ref_idx]
                    finite = deltas[np.isfinite(deltas)]
                    delta_lo, delta_hi = _ci(finite)
                    share_boot = float(np.mean(finite < 0.0)) if len(finite) else float("nan")
                    mask_s = st["scored_mask"]
                    share_gal = (
                        float(np.mean(st["sq"][i, mask_s] < st["sq"][ref_idx, mask_s]))
                        if mask_s.any()
                        else float("nan")
                    )
                    v = lv.verdict(delta_lo, delta_hi)

                note_parts = [
                    "galaxies whose leading volunteer fraction on smooth-or-featured is "
                    f"{kg} (artifact galaxies omitted here)"
                ]
                if st["n_ties"]:
                    note_parts.append(f"includes {st['n_ties']} exact tie(s) on smooth-or-featured")
                if is_ref:
                    note_parts.append("reference set (compared with itself)")
                if st["n_undrawn"] > 0:
                    note_parts.append(
                        f"{st['n_undrawn']} of {n_resamples} resamples drew no scored cells of this (kind, question)"
                    )

                rows.append(
                    {
                        "rung": rep["rung"],
                        "kind": rep["kind"],
                        "validation_set": rep["validation_set"],
                        "job": rep["job"],
                        "stage": rep["stage"],
                        "model": rep["model"],
                        "ref_rung": ref_2018["rung"],
                        "ref_job": ref_2018["job"],
                        "ref_stage": ref_2018["stage"],
                        "first_question_majority": kg,
                        "first_question_label": st["label"],
                        "question": q,
                        "n_galaxies": st["n_galaxies"],
                        "n_cells": st["n_cells"],
                        "rmse": rmse_i,
                        "rmse_lo": rmse_lo,
                        "rmse_hi": rmse_hi,
                        "ref_rmse": rmse_ref,
                        "delta": delta,
                        "delta_lo": delta_lo,
                        "delta_hi": delta_hi,
                        "share_galaxies_lower_error": share_gal,
                        "share_resamples_below_zero": share_boot,
                        "verdict": v,
                        "n_resamples": n_resamples,
                        "seed": seed,
                        "note": "; ".join(note_parts),
                        **meta,
                    }
                )
    return rows


# ladder_examples_questions.csv

def build_examples_questions_rows(
    examples_rows: list[dict],
    bundle: dict[tuple[str, str], dict],
    labels: tuple[list[str], np.ndarray, np.ndarray],
) -> list[dict]:
    """One row per example galaxy and answer."""
    from vlm.data import ANSWER_KEYS, QUESTION_SLICES

    ids, targets, votes = labels
    id_to_idx = {gid: i for i, gid in enumerate(ids)}
    q_index = {q: j for j, q in enumerate(QUESTION_SLICES)}
    t64 = np.asarray(targets, dtype=np.float64)
    v_arr = np.asarray(votes, dtype=np.int64)
    meta = lc.metadata()

    rows: list[dict] = []
    for ex in examples_rows:
        gid = ex["galaxy_id"]
        if gid not in id_to_idx:
            raise AssertionError(f"example galaxy_id {gid!r} not in official test split")
        g_idx = id_to_idx[gid]
        rep_key = (ex["job"], ex["stage"])
        ref_key = (ex["ref_job"], ex["ref_stage"])
        rep_b = bundle[rep_key]
        ref_b = bundle[ref_key]

        rep_pred = rep_b["pred_filled"][g_idx]
        ref_pred = ref_b["pred_filled"][g_idx]
        rep_unparsed = rep_b["unparsed"][g_idx]

        # summed up to check against ladder_examples.csv below
        scored_cnt = 0
        sq_rep_sum = 0.0
        sq_ref_sum = 0.0
        ex_note = str(ex.get("note") or "")
        for a_idx, (q, ans) in enumerate(ANSWER_KEYS):
            q_votes = int(v_arr[g_idx, q_index[q]])
            y_val = float(t64[g_idx, a_idx])
            is_scored = bool(q_votes >= 1 and math.isfinite(y_val))
            p_rep = float(rep_pred[a_idx])
            p_ref = float(ref_pred[a_idx])
            was_unparsed = bool(rep_unparsed[a_idx])

            if is_scored:
                vol_f: float | None = y_val
                sq_r: float | None = (p_rep - y_val) ** 2
                sq_2018: float | None = (p_ref - y_val) ** 2
                sq_diff: float | None = sq_r - sq_2018
                scored_cnt += 1
                sq_rep_sum += sq_r
                sq_ref_sum += sq_2018
            else:
                vol_f = sq_r = sq_2018 = sq_diff = None

            note_parts = []
            if "same underlying run as" in ex_note:
                for piece in ex_note.split("; "):
                    if piece.startswith("same underlying run as"):
                        note_parts.append(piece)
            if was_unparsed:
                note_parts.append("unparsed raw prediction filled as 1/k by the frozen scorer")
            if not is_scored:
                note_parts.append("question received zero volunteer votes on this galaxy (not scored)")

            rows.append(
                {
                    "rung": ex["rung"],
                    "kind": ex["kind"],
                    "validation_set": ex["validation_set"],
                    "job": ex["job"],
                    "stage": ex["stage"],
                    "model": ex["model"],
                    "ref_rung": ex["ref_rung"],
                    "ref_job": ex["ref_job"],
                    "ref_stage": ex["ref_stage"],
                    "direction": ex["direction"],
                    "rank": int(ex["rank"]),
                    "galaxy_id": gid,
                    "n_volunteers": int(ex["n_volunteers"]),
                    "first_question_majority": ex["first_question_majority"],
                    "question": q,
                    "answer": ans,
                    "question_votes": q_votes,
                    "is_scored": is_scored,
                    "vol_fraction": vol_f,
                    "pred_rep": p_rep,
                    "pred_2018": p_ref,
                    "sq_error_rep": sq_r,
                    "sq_error_2018": sq_2018,
                    "sq_error_diff": sq_diff,
                    "pred_rep_unparsed": was_unparsed,
                    "note": "; ".join(note_parts),
                    **meta,
                }
            )

        if scored_cnt != int(ex["n_scored_cells"]):
            raise AssertionError(
                f"{rep_key} {gid}: scored cell count {scored_cnt} != ladder_examples.csv {ex['n_scored_cells']}"
            )
        if abs(sq_rep_sum / scored_cnt - float(ex["error_rep"])) > lc.EXACT:
            raise AssertionError(
                f"{rep_key} {gid}: rebuilt error_rep {sq_rep_sum / scored_cnt!r} != {ex['error_rep']}"
            )
        if abs(sq_ref_sum / scored_cnt - float(ex["error_2018"])) > lc.EXACT:
            raise AssertionError(
                f"{rep_key} {gid}: rebuilt error_2018 {sq_ref_sum / scored_cnt!r} != {ex['error_2018']}"
            )
    return rows


# ladder_throughput.csv

def build_throughput_rows(
    members: list[dict],
    labels: tuple[list[str], np.ndarray, np.ndarray],
    results: Path | None = None,
) -> list[dict]:
    """One row per run with full-test predictions. Superseded runs are left out."""
    base_dir = results or lc.RESULTS
    models_path = base_dir / "tables" / "models.csv"
    framework_by_job = (
        {r["job"]: r["framework"] for r in _read_csv(models_path)}
        if models_path.exists()
        else {}
    )

    eligible = [
        m
        for m in members
        if not m["is_superseded"]
        and m["test_rmse"] is not None
        and (
            m["rung"] == "agent_networks"
            or (m["rung"] == "fine_tuned" and m["kind"] in ("image_encoder_head", "vlm_head"))
        )
    ]

    meta = lc.metadata()
    rows: list[dict] = []
    for m in eligible:
        job, stage = m["job"], m["stage"]
        folder = base_dir / "jobs" / job
        info = _read_json(folder / "job.json") or {}
        nums = info.get("numbers") or {}
        later = approaches.later_of(stage, info)

        _, file_rmse = lc.load_verified_predictions(
            job, stage, recorded_rmse=m["test_rmse"], labels=labels, results=base_dir
        )

        notes: list[str] = []
        sources = [f"results/jobs/{job}/job.json"]

        if later:
            base_stage, which = later
            sub = (info.get("later_stages") or {})[base_stage]
            rec_rel = f"results/jobs/{job}/{sub}/record.json"
            rec = _read_json(folder / sub / "record.json") or {}
            sources.append(rec_rel)

            run_tr_s = float(rec["train_seconds"]) if rec.get("train_seconds") is not None else None
            total_imgs = int(rec["images_seen"]) if rec.get("images_seen") is not None else None
            curve = (rec.get("readings") or {}).get("curve") or []
            kept_idx = ((rec.get("readings") or {}).get("best_on_val_pool") or {}).get("reading")
            kept_r = next((r for r in curve if r.get("reading") == kept_idx), None)
            last_r = curve[-1] if curve else None

            if which == "kept" and kept_r is not None:
                tr_s = float(kept_r["elapsed"]) if kept_r.get("elapsed") is not None else None
                steps = int(kept_r["steps"]) if kept_r.get("steps") is not None else None
                imgs = int(kept_r["images_seen"]) if kept_r.get("images_seen") is not None else None
                if last_r is None or kept_r.get("reading") != last_r.get("reading"):
                    notes.append(
                        f"train_seconds, steps, images_seen, and passes are up to kept reading "
                        f"{kept_r.get('reading')}/{len(curve)} (minute {kept_r.get('minute')}); "
                        f"run_train_seconds is the full training clock shared with {job}/{base_stage}_last"
                    )
                else:
                    notes.append(
                        f"kept reading {kept_r.get('reading')}/{len(curve)} is the last reading "
                        f"(identical weights with {job}/{base_stage}_last)"
                    )
            else:
                tr_s = run_tr_s
                steps = int(rec["steps"]) if rec.get("steps") is not None else None
                imgs = total_imgs
                if str(m.get("prediction_encoding") or "").startswith("same as "):
                    notes.append(f"shared training run and identical weights ({m['prediction_encoding']})")
                else:
                    notes.append(f"last weights of the same training clock as {job}/{base_stage}_kept")

            params = m.get("parameters")
            if params is None and rec.get("params_total", rec.get("params")) is not None:
                params = int(rec.get("params_total", rec.get("params")))
            trainable = (
                int(rec["trainable_params"])
                if rec.get("trainable_params") is not None
                else m.get("trainable_parameters")
            )

            td = rec.get("train_data") if isinstance(rec.get("train_data"), dict) else {}
            rows_per_set = td.get("rows_per_set") or {"gz2": GZ2_TRAIN_ROWS}
            split_rows = int(sum(int(v) for v in rows_per_set.values()))
            per_set = td.get("images_per_set") or nums.get(f"{base_stage}_images_seen_per_set") or {}
            if len(rows_per_set) > 1 and per_set.get("gz2") is not None and total_imgs:
                if which == "kept" and imgs is not None:
                    imgs_gz2 = int(imgs * int(per_set["gz2"]) // int(total_imgs))
                else:
                    imgs_gz2 = int(per_set["gz2"])
                campaigns = ", ".join(sorted(rows_per_set))
                notes.append(
                    f"multi-campaign training ({campaigns}; {split_rows} total training rows, half of every batch GZ2)"
                )
            else:
                imgs_gz2 = imgs
        else:
            sub = "final_second_start" if stage == "f_second_start" else "final"
            rec_rel = f"results/jobs/{job}/{sub}/record.json"
            rec = _read_json(folder / sub / "record.json") or {}
            sources.append(rec_rel)

            run_tr_s = float(rec["train_seconds"]) if rec.get("train_seconds") is not None else m.get("train_seconds")
            tr_s = run_tr_s
            steps = int(rec["steps"]) if rec.get("steps") is not None else None
            imgs = int(rec["images_seen"]) if rec.get("images_seen") is not None else m.get("images_seen")
            imgs_gz2 = imgs
            split_rows = GZ2_TRAIN_ROWS
            params = m.get("parameters")
            trainable = (
                int(rec["trainable_params"])
                if rec.get("trainable_params") is not None
                else m.get("trainable_parameters")
            )

        if trainable is None:
            if m["rung"] == "agent_networks":
                notes.append("trainable_parameters not recorded separately (full network trained)")
            else:
                notes.append("trainable_parameters not recorded in run record")
        if m["kind"] == "vlm_head":
            notes.append("parameters from model safetensors metadata to the nearest million (models.csv)")
        elif m["kind"] == "image_encoder_head":
            notes.append("parameters counts encoder + head (+ LoRA where adapted) in this run")
        if m.get("collapsed_to_constant") is True:
            notes.append("collapsed to a constant answer")

        passes_gz2 = float(imgs_gz2) / float(GZ2_TRAIN_ROWS) if imgs_gz2 is not None else None
        passes_split = float(imgs) / float(split_rows) if imgs is not None and split_rows > 0 else None
        ips = float(imgs) / float(tr_s) if imgs is not None and tr_s and tr_s > 0 else None

        rows.append(
            {
                "rung": m["rung"],
                "kind": m["kind"],
                "job": job,
                "model": m["model"],
                "stage": stage,
                "variant": m["variant"],
                "validation_set": m["validation_set"],
                "is_representative": bool(m.get("is_representative", False)),
                "is_rung_representative": bool(m.get("is_rung_representative", False)),
                "is_kind_representative": bool(m.get("is_kind_representative", False)),
                "framework": framework_by_job.get(job, str(info.get("framework") or "")),
                "parameters": params,
                "trainable_parameters": trainable,
                "train_seconds": tr_s,
                "run_train_seconds": run_tr_s,
                "steps": steps,
                "images_seen": imgs,
                "images_seen_gz2": imgs_gz2,
                "training_split_rows": split_rows,
                "passes_over_gz2_train": passes_gz2,
                "passes_over_training_split": passes_split,
                "images_per_second": ips,
                "test_rmse": float(file_rmse),
                "collapsed_to_constant": m.get("collapsed_to_constant"),
                "note": "; ".join(notes),
                "source": "; ".join(dict.fromkeys(sources)),
                **meta,
            }
        )
    return rows


# all tables

def build_tables_from_preloaded(
    reps: list[dict],
    members: list[dict],
    bundle: dict[tuple[str, str], dict],
    labels: tuple[list[str], np.ndarray, np.ndarray],
    examples_rows: list[dict],
    all_sets: list[analyses.Set],
    analyses_lab: analyses.Labels,
    tables_dir: Path | None = None,
    results: Path | None = None,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
    verify_earlier: bool = True,
    include_throughput: bool = True,
) -> list[Path]:
    """Build and write the tables from loaded inputs, synthetic ones in the tests."""
    _, targets, votes = labels
    base = results or lc.RESULTS

    kbv_rows = build_kind_by_votes_rows(reps, bundle, targets, votes, n_resamples=n_resamples, seed=seed)
    pair_rows = build_pairs_rows(reps, bundle, n_resamples=n_resamples, seed=seed, results=base)
    dec_rows = build_decomposition_rows(
        reps,
        all_sets,
        analyses_lab,
        n_resamples=n_resamples,
        seed=seed,
        results=base,
        verify_earlier=verify_earlier,
    )
    qbk_rows = build_question_by_kind_rows(reps, bundle, targets, votes, n_resamples=n_resamples, seed=seed)
    exq_rows = build_examples_questions_rows(examples_rows, bundle, labels)

    written = [
        lc.write_csv("ladder_kind_by_votes.csv", KIND_BY_VOTES_COLUMNS, kbv_rows, tables_dir=tables_dir),
        lc.write_csv("ladder_pairs.csv", PAIRS_COLUMNS, pair_rows, tables_dir=tables_dir),
        lc.write_csv("ladder_decomposition.csv", DECOMPOSITION_COLUMNS, dec_rows, tables_dir=tables_dir),
        lc.write_csv("ladder_question_by_kind.csv", QUESTION_BY_KIND_COLUMNS, qbk_rows, tables_dir=tables_dir),
        lc.write_csv("ladder_examples_questions.csv", EXAMPLES_QUESTIONS_COLUMNS, exq_rows, tables_dir=tables_dir),
    ]
    if include_throughput:
        tp_rows = build_throughput_rows(members, labels, results=base)
        written.append(lc.write_csv("ladder_throughput.csv", THROUGHPUT_COLUMNS, tp_rows, tables_dir=tables_dir))
    return written


def build_tables(
    tables_dir: Path | None = None,
    results: Path | None = None,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
) -> list[Path]:
    """Write the six tables. Without GZ2_DIR (test labels) nothing is written."""
    labels = lc.load_test_labels()
    if labels is None:
        print("GZ2_DIR is not set (the test labels are needed): ladder detail tables not rebuilt, existing files left")
        return []
    base = results or lc.RESULTS
    ex_path = base / "tables" / "ladder_examples.csv"
    if not ex_path.exists():
        raise FileNotFoundError(f"required input table missing: {ex_path} (run search.ladder_disagreement first)")

    members = lc.load_members(results=base)
    reps = lc.representatives(members, include_kinds=True, results=base)
    bundle = load_representative_detail_bundle(reps, labels, results=base)
    examples_rows = _read_csv(ex_path)
    all_sets = analyses.sets_for("test")
    analyses_lab = analyses.labels("test")

    return build_tables_from_preloaded(
        reps,
        members,
        bundle,
        labels,
        examples_rows,
        all_sets,
        analyses_lab,
        tables_dir=tables_dir,
        results=base,
        n_resamples=n_resamples,
        seed=seed,
        verify_earlier=True,
        include_throughput=True,
    )


def main() -> int:
    build_tables()
    return 0


if __name__ == "__main__":
    sys.exit(main())
