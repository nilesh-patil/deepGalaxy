"""How optimistic is the winner of a program search? Bootstrap over the 300 selection galaxies
(Revision 2 of ``results/protocol_analyses.md``, gap 1 of A4).

    python -m search.reselection        (after ``search.analyses``, needs ``GZ2_DIR`` for the labels)

Each of 2,000 resamples of the 300 galaxies picks the winner again, by lowest RMSE and the earlier round on ties. The
predictions of the candidates (``results/predictions/search_candidates/``) must reproduce the recorded RMSEs and winner.

Optimism is measured in two ways:
  (i)  over the resamples that pick the actual winner: its RMSE on the resample minus its RMSE on ids 301-2,000 of the
       validation pool, which the search did not use. Variant A only, because the pool predictions of variant B come
       from the weights of its later 2-hour run.
  (ii) over all resamples: the RMSE of the picked candidate on the resample minus its RMSE on the galaxies that the
       resample left out.

Writes ``results/tables/winner_reselection.csv``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from . import analyses as A
from . import predictions
from . import job_folders

SEARCHES = (("A", "program_search", "p"), ("B", "text_search", "t"))
NOTE = ("Revision 2, gap 1 (a view chosen after the Revision 1 numbers were known); every candidate's predictions on the "
        "300 are the search's own scoring pass of it, stored in results/predictions/search_candidates/")


def searches():
    """Yields (variant, job, stage, label, candidates), a candidate being (round, name, recorded rmse, ran late)."""
    for variant, folder, stage in SEARCHES:
        for cand_file in job_folders.glob(A.RESULTS, f"*/{folder}/candidates.jsonl"):
            job = cand_file.parent.parent.name
            cands = [(int(r["round"]), r["candidate"], float(r["val_rmse"]), bool(r.get("ran_late")))
                     for r in predictions.scored_candidates(job, variant)]
            yield variant, job, stage, "the whole search", cands
            if any(c[3] for c in cands):
                yield variant, job, f"{stage}_superseded", "the rounds before reopening", [c for c in cands if not c[3]]


def rmse_rows(se: np.ndarray, cells: np.ndarray) -> np.ndarray:
    return np.sqrt(A.ratio(se.sum(-1), cells.sum(-1)))


def build() -> list[Path]:
    from vlm.score import score

    from . import posttraining as pt

    ids = list(predictions.ids("val"))
    targets, votes = pt.labels("val")
    asked = pt.counted(targets, votes)
    y0 = np.where(asked, targets.astype(np.float64), 0.0)
    cells = asked.sum(1).astype(np.float64)
    w = A.draws(300)                                   # (2000, 300)
    out_mask = w == 0                                  # galaxies left out of the resample
    pool_targets, pool_votes = pt.labels("val_pool")
    pool_asked = pt.counted(pool_targets, pool_votes)
    pool_y0 = np.where(pool_asked, pool_targets.astype(np.float64), 0.0)
    if list(predictions.ids("val_pool")[:300]) != ids:
        raise AssertionError("the 300 are not the first 300 of the validation pool")
    stored_pool = {(r["job"], r["stage"]) for r in predictions.manifest() if r["split"] == "val_pool"}
    winners = {(r["job"], r["variant"]): r for r in A.read_csv(A.TABLES / "program_search_winners.csv")}
    out = []
    for variant, job, stage, label, cands in searches():
        se = []
        for rnd, cand, recorded, _ in cands:
            f = pt.filled(predictions.load_candidate(job, variant, rnd))
            check = score(f, targets, votes)["rmse"]
            A.close(check, recorded, f"{job} {variant} round {rnd}: recomputed RMSE against the recorded one")
            se.append(np.where(asked, (f - y0) ** 2, 0.0).sum(1))
        se = np.array(se)                              # (candidates, 300)
        full = rmse_rows(se, cells[None, :])
        for v, c in zip(full, cands):
            A.close(float(v), c[2], f"{job} {variant} round {c[0]}: per-galaxy sums against the recorded RMSE")
        order = [c[0] for c in cands]
        if order != sorted(order):
            raise AssertionError(f"{job} {variant}: candidates are not in round order")
        actual = int(np.lexsort((np.array(order), full))[0])   # lowest RMSE, tie to the earlier round
        wr = winners.get((job, variant), {})
        key = "winner_round" if stage in ("p", "t") else "winner_before_reopening_round"
        if wr.get(key) and int(wr[key]) != cands[actual][0]:
            raise AssertionError(f"{job} {variant}: winner round {cands[actual][0]} against {wr[key]} recorded")
        boot = np.sqrt(A.ratio(w @ se.T, (w @ cells)[:, None]))           # (2000, candidates)
        # argmin takes the first minimum, which is the earlier round
        picked = boot.argmin(axis=1)
        ties = (boot == boot.min(axis=1, keepdims=True)).sum(axis=1)
        oob_cells = out_mask @ cells
        oob = np.sqrt(A.ratio(out_mask @ se.T, oob_cells[:, None]))      # (2000, candidates)
        rows_b = np.arange(len(picked))
        opt_ii = boot[rows_b, picked] - oob[rows_b, picked]
        same = picked == actual
        distinct_pred = len({tuple(np.round(se[i], 15)) for i in set(picked.tolist())})
        row = dict(variant=variant, job=job, stage=stage, candidates_from=label, n_candidates=len(cands),
                   actual_winner_round=cands[actual][0], actual_winner_candidate=cands[actual][1],
                   actual_winner_rmse_300=float(full[actual]), share_resamples_actual_winner_picked=float(same.mean()),
                   n_distinct_candidates_picked=len(set(picked.tolist())),
                   n_distinct_prediction_sets_picked=distinct_pred,
                   share_resamples_with_tied_minimum=float(np.mean(ties > 1)),
                   picked_counts=";".join(f"round {cands[i][0]}: {int((picked == i).sum())}"
                                          for i in sorted(set(picked.tolist()))),
                   n_resamples=len(w), seed=A.SEED, decided_after_test_scores_seen="yes", protocol=A.PROTOCOL)
        A.with_ci(row, "optimism_ii_resample_minus_out_of_resample", float(opt_ii.mean()), opt_ii)
        row["optimism_ii_mean"] = float(opt_ii.mean())
        fixed = boot[:, actual] - oob[:, actual]       # the same quantity with the actual winner held fixed
        row["fixed_winner_resample_minus_out_of_resample_mean"] = float(fixed.mean())
        row["optimism_ii_minus_fixed_mean"] = float((opt_ii - fixed).mean())
        if variant == "A" and (job, stage) in stored_pool:
            f = pt._val(job, stage, "val_pool")
            pse = np.where(pool_asked, (f - pool_y0) ** 2, 0.0).sum(1)
            unused = float(np.sqrt(pse[300:].sum() / pool_asked[300:].sum()))
            opt_i = boot[same, actual] - unused
            row.update(rmse_unused_ids_301_2000=unused, n_resamples_actual_winner_picked=int(same.sum()),
                       optimism_i_mean=float(opt_i.mean()) if same.any() else None)
            if same.any():
                row["optimism_i_lo"], row["optimism_i_hi"] = A.ci(opt_i)
            row["note"] = NOTE
        else:
            row["note"] = NOTE + ("; (i) left empty: the pool predictions of variant B are of the final after its "
                                  "2-hour run, not of the candidate as selected" if variant == "B" else
                                  "; (i) left empty: no pool predictions of this program are stored")
        out.append(row)
    cols = ["variant", "job", "stage", "candidates_from", "n_candidates", "actual_winner_round", "actual_winner_candidate",
            "actual_winner_rmse_300", "share_resamples_actual_winner_picked", "n_distinct_candidates_picked",
            "n_distinct_prediction_sets_picked", "share_resamples_with_tied_minimum", "picked_counts",
            "optimism_ii_mean", "optimism_ii_resample_minus_out_of_resample_lo",
            "optimism_ii_resample_minus_out_of_resample_hi", "fixed_winner_resample_minus_out_of_resample_mean",
            "optimism_ii_minus_fixed_mean", "rmse_unused_ids_301_2000",
            "n_resamples_actual_winner_picked", "optimism_i_mean", "optimism_i_lo", "optimism_i_hi", "note",
            "n_resamples", "seed", "decided_after_test_scores_seen", "protocol"]
    for r in out:
        r.pop("optimism_ii_resample_minus_out_of_resample", None)
    return [A.write_csv("winner_reselection.csv", cols, out)]


if __name__ == "__main__":
    if not os.environ.get("GZ2_DIR"):
        print("GZ2_DIR is not set: the labels are needed; winner_reselection.csv not written")
    elif not predictions.candidates_manifest():
        print("results/predictions/search_candidates/ is empty: winner_reselection.csv not written")
    else:
        build()
