"""Where the representatives of the ladder disagree, galaxy by galaxy, on the full test split.

    python -m search.ladder_disagreement

Rules in ``results/protocol_ladder.md``, intervals are 95% galaxy bootstraps. Writes to ``results/tables``:

``ladder_disagreement.csv``    each ordered pair: share of galaxies where the first has the lower error, rank
                               correlation, overlap of the worst tenths, clearly better or worse galaxies
``ladder_by_galaxy_kind.csv``  error by number of root votes and by leading answer to ``smooth-or-featured``
``ladder_examples.csv``        the twelve galaxies with the largest gap to the 2018 network, in each direction
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import analyses, analysis, ladder_common as lc

N_EXAMPLES_PER_DIRECTION = 12
WORST_TENTH_FRACTION = 0.10

FIRST_QUESTION = "smooth-or-featured"
FIRST_QUESTION_LABELS = {
    "smooth": "smooth",
    "featured-or-disk": "features or disk",
    "artifact": "star or artifact",
}

DISAGREEMENT_COLUMNS = [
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
    "mean_per_galaxy_error_a",
    "mean_per_galaxy_error_b",
    "pooled_mse_a",
    "pooled_mse_b",
    "share_a_lower",
    "share_a_lower_lo",
    "share_a_lower_hi",
    "n_a_strictly_lower",
    "n_tied",
    "n_b_strictly_lower",
    "rank_correlation",
    "worst_tenth_n",
    "worst_tenth_error_share_a",
    "worst_tenth_error_share_b",
    "worst_tenth_overlap",
    "clearly_threshold",
    "n_clearly_better",
    "n_clearly_worse",
    "n_resamples",
    "seed",
    "note",
    *lc.METADATA_COLUMNS,
]

BY_GALAXY_KIND_COLUMNS = [
    "rung",
    "kind",
    "validation_set",
    "job",
    "stage",
    "model",
    "split_by",
    "group",
    "group_label",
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
    "n_resamples",
    "seed",
    "note",
    *lc.METADATA_COLUMNS,
]

EXAMPLES_COLUMNS = [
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
    "n_scored_cells",
    "first_question_majority",
    "error_rep",
    "error_2018",
    "error_diff",
    "abs_error_gap",
    "vol_smooth",
    "vol_featured_or_disk",
    "vol_artifact",
    "pred_rep_smooth",
    "pred_rep_featured_or_disk",
    "pred_rep_artifact",
    "pred_2018_smooth",
    "pred_2018_featured_or_disk",
    "pred_2018_artifact",
    "note",
    *lc.METADATA_COLUMNS,
]


def average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks, ties get their average rank."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sx = arr[order]
    change = np.empty(n + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    if n > 1:
        change[1:-1] = sx[1:] != sx[:-1]
    edges = np.flatnonzero(change)
    ranks_sorted = np.empty(n, dtype=np.float64)
    for start, stop in zip(edges[:-1], edges[1:]):
        ranks_sorted[start:stop] = 0.5 * (start + 1 + stop)
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks_sorted
    return out


def spearman_rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    rx = average_ranks(x)
    ry = average_ranks(y)
    if len(rx) == 0:
        return float("nan")
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    nx = float(np.dot(dx, dx))
    ny = float(np.dot(dy, dy))
    if nx == 0.0 or ny == 0.0:
        return float("nan")
    if np.array_equal(rx, ry):
        return 1.0
    corr = float(np.dot(dx, dy) / math.sqrt(nx * ny))
    return max(-1.0, min(1.0, corr))


def worst_tenth_indices(err: np.ndarray, ids: list[str], fraction: float = WORST_TENTH_FRACTION) -> np.ndarray:
    """Indices of the worst ``ceil(fraction * N)`` galaxies, ties broken by galaxy id."""
    n = len(err)
    k = max(1, int(math.ceil(fraction * n)))
    order = sorted(range(n), key=lambda i: (-float(err[i]), ids[i]))
    return np.asarray(order[:k], dtype=np.int64)


def _ci(draws: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(draws, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return float("nan"), float("nan")
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_weighted_mean_matrix(
    num: np.ndarray,
    den: np.ndarray | None = None,
    n: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Galaxy bootstrap of ``sum(num[:, j]) / sum(den[:, j])`` for all columns ``j`` at once.

    Draws the same galaxies as ``ladder_common.bootstrap_weighted_mean``. Returns the point estimates, the resamples of
    shape ``(n, K)`` and, per column, the number of resamples whose denominator was zero.
    """
    num_arr = np.asarray(num, dtype=np.float64)
    if num_arr.ndim == 1:
        num_arr = num_arr[:, None]
    size, n_cols = num_arr.shape
    if den is None:
        den_arr = np.ones((size, n_cols), dtype=np.float64)
    else:
        den_arr = np.asarray(den, dtype=np.float64)
        if den_arr.ndim == 1:
            den_arr = den_arr[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        point = num_arr.sum(axis=0) / den_arr.sum(axis=0)

    rng = np.random.default_rng(seed)
    chunk = analysis.CHUNK
    boot = np.empty((n, n_cols), dtype=np.float64)
    n_undrawn = np.zeros(n_cols, dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        for start in range(0, n, chunk):
            m = min(chunk, n - start)
            idx = rng.integers(0, size, size=(m, size))
            counts = np.bincount(
                (idx + (np.arange(m) * size)[:, None]).ravel(), minlength=m * size
            ).reshape(m, size).astype(np.float64)
            d = counts @ den_arr
            n_undrawn += (d == 0).sum(axis=0)
            boot[start:start + m] = (counts @ num_arr) / d
    return point, boot, n_undrawn


def _first_question_slice() -> slice:
    from vlm.data import QUESTION_SLICES

    return QUESTION_SLICES[FIRST_QUESTION]


def _first_question_answers() -> list[str]:
    from vlm.data import QUESTIONS

    return list(QUESTIONS[FIRST_QUESTION])


def _load_representative_bundle(
    reps: list[dict],
    labels: tuple[list[str], np.ndarray, np.ndarray],
    results: Path | None = None,
) -> dict[tuple[str, str], dict]:
    """Per-galaxy errors and first-question predictions of each distinct (job, stage), checked against the scorer."""
    _, targets, votes = labels
    sl0 = _first_question_slice()
    cache: dict[tuple[str, str], dict] = {}
    for rep in reps:
        key = (rep["job"], rep["stage"])
        if key in cache:
            continue
        recorded = rep.get("member", {}).get("test_rmse")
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
            raise AssertionError(
                f"{rep['job']}/{rep['stage']}: cell-weighted mean per-galaxy error {pooled_mse!r} "
                f"differs from file RMSE^2 {file_rmse * file_rmse!r}"
            )
        p_filled, _, _, _ = lc.scored_cells(pred, targets, votes)
        raw_q0_unparsed = ~np.isfinite(np.asarray(pred[:, sl0], dtype=np.float64))
        cache[key] = {
            "sq": err["sq"],
            "cells": cells,
            "per_gal": per_gal,
            "pooled_mse": pooled_mse,
            "rmse": file_rmse,
            "recorded_rmse": recorded,
            "pred_q0": p_filled[:, sl0].copy(),
            "q0_unparsed": raw_q0_unparsed,
        }
    return cache


def _find_2018_representative(reps: list[dict]) -> dict:
    matches = [r for r in reps if r["rung"] == "network_2018"]
    if len(matches) != 1:
        raise AssertionError(f"expected exactly one network_2018 representative, found {len(matches)}")
    return matches[0]


def _same_set_note(rep_a: dict, rep_b: dict) -> str:
    if rep_a is rep_b:
        return "same representative compared with itself"
    if (rep_a["job"], rep_a["stage"]) == (rep_b["job"], rep_b["stage"]):
        return "both representative entries select the same underlying run"
    return ""


def _build_disagreement_rows(
    reps: list[dict],
    bundle: dict[tuple[str, str], dict],
    ids: list[str],
    ref_2018: dict,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
) -> list[dict]:
    n_gal = len(ids)
    ref_err = bundle[(ref_2018["job"], ref_2018["stage"])]["per_gal"]
    clearly_threshold = float(np.median(ref_err))

    unique_keys = list(dict.fromkeys((r["job"], r["stage"]) for r in reps))
    worst_idx = {k: worst_tenth_indices(bundle[k]["per_gal"], ids) for k in unique_keys}
    worst_set = {k: set(worst_idx[k].tolist()) for k in unique_keys}
    worst_n = len(worst_idx[unique_keys[0]])
    worst_share = {}
    mean_err = {}
    for k in unique_keys:
        e = bundle[k]["per_gal"]
        mean_err[k] = float(e.mean())
        tot = float(e.sum())
        worst_share[k] = float(e[worst_idx[k]].sum() / tot) if tot > 0 else float("nan")

    # Paired bootstrap of the share of galaxies where a has the lower error. A tie counts 0.5, so the shares of (a, b)
    # and (b, a) add up to 1 on every resample.
    unordered_pairs = [
        (unique_keys[i], unique_keys[j])
        for i in range(len(unique_keys))
        for j in range(i + 1, len(unique_keys))
    ]
    pair_ci: dict[tuple[tuple[str, str], tuple[str, str]], tuple[float, float, float]] = {}
    if unordered_pairs:
        win_cols = []
        for ka, kb in unordered_pairs:
            ea = bundle[ka]["per_gal"]
            eb = bundle[kb]["per_gal"]
            w = np.where(ea < eb, 1.0, np.where(ea == eb, 0.5, 0.0))
            win_cols.append(w)
        win_mat = np.stack(win_cols, axis=1)
        pts, boot, _ = bootstrap_weighted_mean_matrix(win_mat, None, n=n_resamples, seed=seed)
        for idx, (ka, kb) in enumerate(unordered_pairs):
            lo, hi = _ci(boot[:, idx])
            pt = float(pts[idx])
            pair_ci[(ka, kb)] = (pt, lo, hi)
            lo_rev, hi_rev = _ci(1.0 - boot[:, idx])
            pair_ci[(kb, ka)] = (float(1.0 - pt), lo_rev, hi_rev)

    pair_corr: dict[tuple[tuple[str, str], tuple[str, str]], float] = {}
    pair_overlap: dict[tuple[tuple[str, str], tuple[str, str]], float] = {}
    for k in unique_keys:
        e = bundle[k]["per_gal"]
        pair_corr[(k, k)] = 1.0 if np.ptp(e) > 0 else float("nan")
        pair_overlap[(k, k)] = 1.0
    for ka, kb in unordered_pairs:
        c = spearman_rank_correlation(bundle[ka]["per_gal"], bundle[kb]["per_gal"])
        ov = len(worst_set[ka] & worst_set[kb]) / worst_n
        pair_corr[(ka, kb)] = pair_corr[(kb, ka)] = c
        pair_overlap[(ka, kb)] = pair_overlap[(kb, ka)] = ov

    tie_note = (
        "ties in per-galaxy error count as 0.5 toward share_a_lower; "
        "clearly_threshold is the median per-galaxy error of the network_2018 representative; "
        "worst tenth breaks ties by galaxy_id"
    )
    meta = lc.metadata()
    rows: list[dict] = []
    for rep_a in reps:
        ka = (rep_a["job"], rep_a["stage"])
        ea = bundle[ka]["per_gal"]
        for rep_b in reps:
            kb = (rep_b["job"], rep_b["stage"])
            eb = bundle[kb]["per_gal"]
            if ka == kb:
                share, lo, hi = 0.5, 0.5, 0.5
                n_a_low, n_tied, n_b_low = 0, n_gal, 0
                n_better, n_worse = 0, 0
            else:
                share, lo, hi = pair_ci[(ka, kb)]
                n_a_low = int(np.sum(ea < eb))
                n_tied = int(np.sum(ea == eb))
                n_b_low = int(np.sum(ea > eb))
                n_better = int(np.sum((eb - ea) > clearly_threshold))
                n_worse = int(np.sum((ea - eb) > clearly_threshold))
            same_note = _same_set_note(rep_a, rep_b)
            note = "; ".join(x for x in (same_note, tie_note) if x)
            rows.append(
                {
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
                    "mean_per_galaxy_error_a": mean_err[ka],
                    "mean_per_galaxy_error_b": mean_err[kb],
                    "pooled_mse_a": bundle[ka]["pooled_mse"],
                    "pooled_mse_b": bundle[kb]["pooled_mse"],
                    "share_a_lower": share,
                    "share_a_lower_lo": lo,
                    "share_a_lower_hi": hi,
                    "n_a_strictly_lower": n_a_low,
                    "n_tied": n_tied,
                    "n_b_strictly_lower": n_b_low,
                    "rank_correlation": pair_corr[(ka, kb)],
                    "worst_tenth_n": worst_n,
                    "worst_tenth_error_share_a": worst_share[ka],
                    "worst_tenth_error_share_b": worst_share[kb],
                    "worst_tenth_overlap": pair_overlap[(ka, kb)],
                    "clearly_threshold": clearly_threshold,
                    "n_clearly_better": n_better,
                    "n_clearly_worse": n_worse,
                    "n_resamples": n_resamples,
                    "seed": seed,
                    "note": note,
                    **meta,
                }
            )
    return rows


def _galaxy_groups(targets: np.ndarray, votes: np.ndarray) -> tuple[list[tuple[str, str, str, np.ndarray, str]], list[str]]:
    root_votes = votes[:, 0]
    sl0 = _first_question_slice()
    answers = _first_question_answers()
    y0 = np.asarray(targets[:, sl0], dtype=np.float64)
    if not np.isfinite(y0).all():
        raise AssertionError("missing volunteer fractions on smooth-or-featured")
    max_y0 = y0.max(axis=1, keepdims=True)
    tied_q0 = (y0 == max_y0).sum(axis=1) > 1
    top_idx = y0.argmax(axis=1)
    majority_labels = [answers[int(i)] for i in top_idx]

    groups: list[tuple[str, str, str, np.ndarray, str]] = []
    empty_bins = []
    for bin_name, lo, hi in analyses.N_BINS:
        mask = (root_votes >= lo) & (root_votes <= hi)
        if not mask.any():
            empty_bins.append(bin_name)
            continue
        extra = (
            f"root volunteer count (smooth-or-featured total votes) in {bin_name}"
            + (f"; empty bins omitted: {', '.join(empty_bins)}" if empty_bins else "")
        )
        groups.append(("vote_count_bin", bin_name, f"{bin_name} votes", mask, extra))

    for k, ans in enumerate(answers):
        mask = top_idx == k
        if not mask.any():
            continue
        n_ties_here = int((mask & tied_q0).sum())
        tie_info = (
            f"; includes {n_ties_here} exact ties on smooth-or-featured assigned to first-listed answer"
            if n_ties_here
            else ""
        )
        note = (
            "leading volunteer vote fraction on smooth-or-featured (ties to first-listed answer, "
            "matching search/approaches.py and search/analyses.py)" + tie_info
        )
        groups.append(("first_question_majority", ans, FIRST_QUESTION_LABELS[ans], mask, note))

    return groups, majority_labels


def _build_by_galaxy_kind_rows(
    reps: list[dict],
    bundle: dict[tuple[str, str], dict],
    targets: np.ndarray,
    votes: np.ndarray,
    ref_2018: dict,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
) -> tuple[list[dict], list[str]]:
    groups, majority_labels = _galaxy_groups(targets, votes)
    ref_key = (ref_2018["job"], ref_2018["stage"])
    ref_err = bundle[ref_key]["per_gal"]
    unique_keys = list(dict.fromkeys((r["job"], r["stage"]) for r in reps))

    # All ratios go through one bootstrap pass. Three columns per group and set:
    #   mean:  sum(err * mask) / sum(mask)
    #   delta: sum((err - ref_err) * mask) / sum(mask), against the 2018 network
    #   mse:   sum(sq * mask) / sum(cells * mask)
    num_cols: list[np.ndarray] = []
    den_cols: list[np.ndarray] = []
    col_map: dict[tuple[int, tuple[str, str], str], int] = {}

    for g_idx, (_, _, _, mask, _) in enumerate(groups):
        m_f = mask.astype(np.float64)
        for k in unique_keys:
            b = bundle[k]
            e = b["per_gal"]
            sq = b["sq"]
            cells = b["cells"]

            col_map[(g_idx, k, "mean")] = len(num_cols)
            num_cols.append(np.where(mask, e, 0.0))
            den_cols.append(m_f)

            col_map[(g_idx, k, "delta")] = len(num_cols)
            num_cols.append(np.where(mask, e - ref_err, 0.0))
            den_cols.append(m_f)

            col_map[(g_idx, k, "mse")] = len(num_cols)
            num_cols.append(np.where(mask, sq, 0.0))
            den_cols.append(np.where(mask, cells, 0.0))

    num_mat = np.stack(num_cols, axis=1)
    den_mat = np.stack(den_cols, axis=1)
    pts, boot, n_undrawn = bootstrap_weighted_mean_matrix(num_mat, den_mat, n=n_resamples, seed=seed)

    meta = lc.metadata()
    rows: list[dict] = []
    for g_idx, (split_by, group, group_label, mask, base_note) in enumerate(groups):
        n_gal_g = int(mask.sum())
        for rep in reps:
            k = (rep["job"], rep["stage"])
            b = bundle[k]
            n_cells_g = int(round(float(b["cells"][mask].sum())))

            c_mean = col_map[(g_idx, k, "mean")]
            mean_pt = float(pts[c_mean])
            mean_lo, mean_hi = _ci(boot[:, c_mean])

            c_delta = col_map[(g_idx, k, "delta")]
            if k == ref_key:
                delta_pt, delta_lo, delta_hi = 0.0, 0.0, 0.0
            else:
                delta_pt = float(pts[c_delta])
                delta_lo, delta_hi = _ci(boot[:, c_delta])

            c_mse = col_map[(g_idx, k, "mse")]
            mse_pt = float(pts[c_mse])
            mse_lo, mse_hi = _ci(boot[:, c_mse])
            rmse_pt = math.sqrt(max(mse_pt, 0.0))
            rmse_boot = np.sqrt(np.maximum(boot[:, c_mse], 0.0))
            rmse_lo, rmse_hi = _ci(rmse_boot)

            undrawn = int(n_undrawn[c_mean])
            note_parts = [base_note]
            if undrawn > 0:
                note_parts.append(
                    f"{undrawn} of {n_resamples} resamples draw none of this group's galaxies "
                    "and are left out of its interval (conditional on the group being drawn)"
                )
            if n_gal_g == 1:
                note_parts.append("single galaxy in group: interval has zero width")
            rows.append(
                {
                    "rung": rep["rung"],
                    "kind": rep["kind"],
                    "validation_set": rep["validation_set"],
                    "job": rep["job"],
                    "stage": rep["stage"],
                    "model": rep["model"],
                    "split_by": split_by,
                    "group": group,
                    "group_label": group_label,
                    "n_galaxies": n_gal_g,
                    "n_cells": n_cells_g,
                    "mean_cells_per_galaxy": n_cells_g / n_gal_g,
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
                    "n_resamples": n_resamples,
                    "seed": seed,
                    "note": "; ".join(note_parts),
                    **meta,
                }
            )
    return rows, majority_labels


def _build_examples_rows(
    reps: list[dict],
    bundle: dict[tuple[str, str], dict],
    ids: list[str],
    targets: np.ndarray,
    votes: np.ndarray,
    majority_labels: list[str],
    ref_2018: dict,
    n_per_direction: int = N_EXAMPLES_PER_DIRECTION,
) -> list[dict]:
    ref_key = (ref_2018["job"], ref_2018["stage"])
    ref_b = bundle[ref_key]
    ref_err = ref_b["per_gal"]
    ref_q0 = ref_b["pred_q0"]
    sl0 = _first_question_slice()
    y0 = np.asarray(targets[:, sl0], dtype=np.float64)
    root_votes = votes[:, 0]
    n_gal = len(ids)
    take = min(n_per_direction, n_gal)
    meta = lc.metadata()

    # the best fine_tuned run of all kinds is also the best of its own kind, noted below
    kind_keys = {
        (r["job"], r["stage"]): r["kind"]
        for r in reps
        if r["rung"] == "fine_tuned" and r["kind"] != lc.WHOLE_RUNG
    }

    rows: list[dict] = []
    for rep in reps:
        if rep["rung"] == "network_2018":
            continue
        k = (rep["job"], rep["stage"])
        rep_b = bundle[k]
        rep_err = rep_b["per_gal"]
        rep_q0 = rep_b["pred_q0"]
        rep_unparsed = rep_b["q0_unparsed"]
        cells = rep_b["cells"]

        alias_note = ""
        if rep["rung"] == "fine_tuned" and rep["kind"] == lc.WHOLE_RUNG and k in kind_keys:
            alias_note = f"same underlying run as fine_tuned/{kind_keys[k]} on {rep['validation_set']}"

        better_order = sorted(range(n_gal), key=lambda i: (-(float(ref_err[i]) - float(rep_err[i])), ids[i]))[:take]
        worse_order = sorted(range(n_gal), key=lambda i: (-(float(rep_err[i]) - float(ref_err[i])), ids[i]))[:take]

        for direction, indices in (("better_than_2018", better_order), ("worse_than_2018", worse_order)):
            for rank, i in enumerate(indices, start=1):
                err_rep_i = float(rep_err[i])
                err_2018_i = float(ref_err[i])
                diff_i = err_rep_i - err_2018_i
                note_parts = []
                if alias_note:
                    note_parts.append(alias_note)
                if bool(rep_unparsed[i].any()):
                    note_parts.append(
                        "representative had an unparsed smooth-or-featured value on this galaxy (filled as 1/3 by the scorer)"
                    )
                if direction == "better_than_2018" and diff_i >= 0:
                    note_parts.append("fewer than twelve galaxies had lower error than the 2018 network")
                if direction == "worse_than_2018" and diff_i <= 0:
                    note_parts.append("fewer than twelve galaxies had higher error than the 2018 network")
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
                        "direction": direction,
                        "rank": rank,
                        "galaxy_id": ids[i],
                        "n_volunteers": int(root_votes[i]),
                        "n_scored_cells": int(round(float(cells[i]))),
                        "first_question_majority": majority_labels[i],
                        "error_rep": err_rep_i,
                        "error_2018": err_2018_i,
                        "error_diff": diff_i,
                        "abs_error_gap": abs(diff_i),
                        "vol_smooth": float(y0[i, 0]),
                        "vol_featured_or_disk": float(y0[i, 1]),
                        "vol_artifact": float(y0[i, 2]),
                        "pred_rep_smooth": float(rep_q0[i, 0]),
                        "pred_rep_featured_or_disk": float(rep_q0[i, 1]),
                        "pred_rep_artifact": float(rep_q0[i, 2]),
                        "pred_2018_smooth": float(ref_q0[i, 0]),
                        "pred_2018_featured_or_disk": float(ref_q0[i, 1]),
                        "pred_2018_artifact": float(ref_q0[i, 2]),
                        "note": "; ".join(note_parts),
                        **meta,
                    }
                )
    return rows


def build_tables_from_bundle(
    reps: list[dict],
    bundle: dict[tuple[str, str], dict],
    labels: tuple[list[str], np.ndarray, np.ndarray],
    tables_dir: Path | None = None,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
    n_examples: int = N_EXAMPLES_PER_DIRECTION,
) -> list[Path]:
    ids, targets, votes = labels
    ref_2018 = _find_2018_representative(reps)

    dis_rows = _build_disagreement_rows(reps, bundle, ids, ref_2018, n_resamples=n_resamples, seed=seed)
    kind_rows, majority_labels = _build_by_galaxy_kind_rows(
        reps, bundle, targets, votes, ref_2018, n_resamples=n_resamples, seed=seed
    )
    ex_rows = _build_examples_rows(
        reps, bundle, ids, targets, votes, majority_labels, ref_2018, n_per_direction=n_examples
    )

    return [
        lc.write_csv("ladder_disagreement.csv", DISAGREEMENT_COLUMNS, dis_rows, tables_dir=tables_dir),
        lc.write_csv("ladder_by_galaxy_kind.csv", BY_GALAXY_KIND_COLUMNS, kind_rows, tables_dir=tables_dir),
        lc.write_csv("ladder_examples.csv", EXAMPLES_COLUMNS, ex_rows, tables_dir=tables_dir),
    ]


def build_tables(
    tables_dir: Path | None = None,
    results: Path | None = None,
    n_resamples: int = lc.N_RESAMPLES,
    seed: int = lc.SEED,
    n_examples: int = N_EXAMPLES_PER_DIRECTION,
) -> list[Path]:
    """Load labels and predictions and write the three tables. Needs ``GZ2_DIR`` for the test labels."""
    labels = lc.load_test_labels()
    if labels is None:
        print("GZ2_DIR is not set: the test labels are needed; nothing written")
        return []
    reps = lc.representatives(include_kinds=True, results=results)
    bundle = _load_representative_bundle(reps, labels, results=results)
    return build_tables_from_bundle(
        reps,
        bundle,
        labels,
        tables_dir=tables_dir,
        n_resamples=n_resamples,
        seed=seed,
        n_examples=n_examples,
    )


def main() -> None:
    build_tables()


if __name__ == "__main__":
    main()
