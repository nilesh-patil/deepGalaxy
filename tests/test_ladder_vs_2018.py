"""Tests of search/ladder_vs_2018.py: the verdict rule, a synthetic comparison, and the committed table.

The rebuild of results/tables/ladder_vs_2018.csv needs GZ2_DIR.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from search import analysis, ladder_common as lc, ladder_vs_2018 as lv, predictions
from vlm.data import N_ANSWERS, QUESTION_SLICES

REPO = Path(__file__).resolve().parent.parent
TABLE_PATH = REPO / "results" / "tables" / "ladder_vs_2018.csv"


def _synthetic_fixture():
    rng = np.random.default_rng(123)
    n_gal = 160
    n_q = len(QUESTION_SLICES)
    targets = rng.random((n_gal, N_ANSWERS)).astype(np.float32)
    votes = rng.integers(0, 25, size=(n_gal, n_q)).astype(np.int32)
    votes[:, 0] = rng.integers(1, 25, size=n_gal)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        if not (votes[:, j] >= 1).any():
            votes[0, j] = 5
        targets[votes[:, j] == 0, sl] = np.nan

    t64 = np.where(np.isfinite(targets), targets.astype(np.float64), 0.5)
    pred_ref = np.clip(t64 + rng.normal(0.0, 0.14, size=(n_gal, N_ANSWERS)), 0.0, 1.0)
    pred_better = np.clip(t64 + rng.normal(0.0, 0.06, size=(n_gal, N_ANSWERS)), 0.0, 1.0)
    pred_worse = np.clip(t64 + rng.normal(0.0, 0.28, size=(n_gal, N_ANSWERS)), 0.0, 1.0)
    # better on the first 4 questions, identical on the 5th, worse on the other 5
    pred_mixed = pred_ref.copy()
    for j, sl in enumerate(QUESTION_SLICES.values()):
        if j < 4:
            pred_mixed[:, sl] = pred_better[:, sl]
        elif j > 4:
            pred_mixed[:, sl] = pred_worse[:, sl]

    specs = [
        ("network_2018", "", "baseline", "baseline", "recomputed_bn_best", True, True, False, pred_ref),
        ("agent_networks", "", "cnn-toy", "cnn-toy", "f", True, True, False, pred_better),
        ("vlm_plain_prompt", "", "vlm-toy", "vlm-toy", "o", True, True, False, pred_worse),
        ("fine_tuned", "vlm_head", "ft-toy", "ft-toy", "f", True, False, True, pred_mixed),
    ]
    members = []
    errors = []
    for rung, kind, job, model, stage, is_rep, is_rung_rep, is_kind_rep, pred in specs:
        err = lc.per_galaxy_errors_from_arrays(pred, targets, votes)
        err["job"] = job
        err["stage"] = stage
        err["prediction_file"] = f"results/predictions/{job}/{stage}.test.npz"
        members.append(
            {
                "rung": rung,
                "kind": kind,
                "job": job,
                "model": model,
                "stage": stage,
                "variant": stage,
                "validation_set": lc.VAL_300,
                "val_rmse": err["rmse"],
                "test_rmse": err["rmse"],
                "has_full_test_predictions": True,
                "is_superseded": False,
                "is_representative": is_rep,
                "is_rung_representative": is_rung_rep,
                "is_kind_representative": is_kind_rep,
                "representative_reason": f"{rung}: synthetic representative" if is_rep else "",
                "prediction_file": err["prediction_file"],
                "prediction_encoding": "float32, bytes shuffled",
            }
        )
        errors.append(err)
    return members, errors


def test_verdict_rule_and_zero_boundaries():
    assert lv.verdict(-0.02, -1e-12) == "better"
    assert lv.verdict(-0.02, 0.0) == "not separated"
    assert lv.verdict(0.0, 0.02) == "not separated"
    assert lv.verdict(0.0, 0.0) == "not separated"
    assert lv.verdict(-0.005, 0.005) == "not separated"
    assert lv.verdict(1e-12, 0.02) == "worse"
    assert lv.verdict(float("nan"), 0.01) == "not separated"


def test_synthetic_comparison_self_zero_additivity_bootstrap_and_determinism(tmp_path):
    members, errors = _synthetic_fixture()
    rows_a = lv.compare_error_dicts(members, errors, ref_idx=0, n_resamples=400, seed=0)
    rows_b = lv.compare_error_dicts(members, errors, ref_idx=0, n_resamples=400, seed=0)
    assert rows_a == rows_b

    p1 = lc.write_csv("run1.csv", lv.COLUMNS, rows_a, tables_dir=tmp_path)
    p2 = lc.write_csv("run2.csv", lv.COLUMNS, rows_b, tables_dir=tmp_path)
    assert p1.read_bytes() == p2.read_bytes()

    with open(p1, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
    assert header == lv.COLUMNS
    assert len(rows_a) == len(members) * len(lv.ROW_QUESTIONS)

    block_size = len(lv.ROW_QUESTIONS)
    for i, m in enumerate(members):
        block = rows_a[i * block_size : (i + 1) * block_size]
        assert [r["question"] for r in block] == list(lv.ROW_QUESTIONS)
        all_row = block[0]
        q_rows = block[1:-1]
        count_row = block[-1]

        for r in [all_row, *q_rows]:
            assert abs(r["delta"] - (r["rmse"] - r["ref_rmse"])) <= 1e-15
            assert r["decided_after_test_scores_seen"] == "yes"
            assert r["protocol"] == lc.PROTOCOL

        # the questions add up to the whole score
        assert sum(r["n_cells"] for r in q_rows) == all_row["n_cells"]
        rebuilt_set = math.sqrt(sum(r["n_cells"] * (r["rmse"] ** 2) for r in q_rows) / all_row["n_cells"])
        rebuilt_ref = math.sqrt(sum(r["n_cells"] * (r["ref_rmse"] ** 2) for r in q_rows) / all_row["n_cells"])
        assert abs(rebuilt_set - all_row["rmse"]) <= 1e-12
        assert abs(rebuilt_ref - all_row["ref_rmse"]) <= 1e-12

        assert count_row["questions_better"] == sum(1 for r in q_rows if r["verdict"] == "better")
        assert count_row["questions_worse"] == sum(1 for r in q_rows if r["verdict"] == "worse")
        assert count_row["questions_not_separated"] == sum(1 for r in q_rows if r["verdict"] == "not separated")
        assert (
            count_row["questions_better"]
            + count_row["questions_worse"]
            + count_row["questions_not_separated"]
            == len(lv.QUESTIONS)
        )

        if i == 0:
            for r in [all_row, *q_rows]:
                assert r["delta"] == 0.0
                assert r["delta_lo"] == 0.0
                assert r["delta_hi"] == 0.0
                assert r["share_galaxies_lower_error"] == 0.0
                assert r["share_resamples_below_zero"] == 0.0
                assert r["verdict"] == "not separated"
            assert (
                count_row["questions_better"],
                count_row["questions_worse"],
                count_row["questions_not_separated"],
            ) == (0, 0, len(lv.QUESTIONS))
        else:
            direct = lc.bootstrap_paired_rmse(errors[i]["sq"], errors[0]["sq"], errors[0]["cells"], n=400, seed=0)
            assert abs(all_row["delta"] - direct["delta"]) <= 1e-15
            assert abs(all_row["delta_lo"] - direct["delta_lo"]) <= 1e-15
            assert abs(all_row["delta_hi"] - direct["delta_hi"]) <= 1e-15
            assert abs(all_row["share_resamples_below_zero"] - direct["share_below_zero"]) <= 1e-15
            scored = errors[0]["cells"] > 0
            expected_share = float(np.mean(errors[i]["sq"][scored] < errors[0]["sq"][scored]))
            assert abs(all_row["share_galaxies_lower_error"] - expected_share) <= 1e-15

    # the mixed predictor: 4 better, 5 worse, 1 identical
    mixed_count = rows_a[4 * block_size - 1]
    assert mixed_count["questions_better"] == 4
    assert mixed_count["questions_worse"] == 5
    assert mixed_count["questions_not_separated"] == 1


def _stored_file_rmse(job: str, stage: str, recorded_rmse: float) -> tuple[float, float]:
    """RMSE the stored file must give, and the tolerance, as ladder_common checks it."""
    kind = predictions.source_kind(job, stage, "test")
    if kind == "npy":
        return recorded_rmse, lc.EXACT
    check_spec = analysis.saved_check(job, stage)
    if check_spec is not None:
        check_path, keys = check_spec
        saved = json.loads((REPO / "results" / "jobs" / job / check_path).read_text())
        for k in keys:
            saved = saved[k]
        return float(saved), lc.EXACT
    return recorded_rmse, lc.EXACT


def test_real_table_columns_order_self_zero_additivity_and_stored_rmses():
    if not TABLE_PATH.exists():
        pytest.skip("results/tables/ladder_vs_2018.csv not present")

    with open(TABLE_PATH, newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == lv.COLUMNS
        rows = list(reader)

    members = lc.load_members()
    expected_members = lv.ordered_members(members)
    ref = lv.reference_representative(members)
    assert (ref["job"], ref["stage"]) == ("baseline", "recomputed_bn_best")

    block_size = len(lv.ROW_QUESTIONS)
    assert len(rows) == len(expected_members) * block_size

    all_reps = {(r["job"], r["stage"]) for r in lc.representatives(members, include_kinds=True)}
    rung_reps = {
        (r["job"], r["stage"])
        for r in lc.representatives(members, include_kinds=True)
        if r["kind"] == lc.WHOLE_RUNG
    }
    kind_reps = {
        (r["job"], r["stage"])
        for r in lc.representatives(members, include_kinds=True)
        if r["kind"] != lc.WHOLE_RUNG
    }

    ref_expected_rmse, _ = _stored_file_rmse(ref["job"], ref["stage"], ref["member"]["test_rmse"])

    seen_reps = set()
    for i, m in enumerate(expected_members):
        block = rows[i * block_size : (i + 1) * block_size]
        assert [r["question"] for r in block] == list(lv.ROW_QUESTIONS)
        key = (m["job"], m["stage"])

        for r in block:
            assert (r["rung"], r["kind"], r["job"], r["stage"]) == (m["rung"], m["kind"], m["job"], m["stage"])
            assert (r["ref_rung"], r["ref_job"], r["ref_stage"]) == ("network_2018", ref["job"], ref["stage"])
            assert r["is_representative"] == str(key in all_reps)
            assert r["is_rung_representative"] == str(key in rung_reps)
            assert r["is_kind_representative"] == str(key in kind_reps)
            assert r["decided_after_test_scores_seen"] == "yes"
            assert r["protocol"] == lc.PROTOCOL
            assert r["n_resamples"] == str(lc.N_RESAMPLES)
            assert r["seed"] == str(lc.SEED)
        if key in all_reps:
            seen_reps.add(key)

        all_row = block[0]
        q_rows = block[1:-1]
        count_row = block[-1]

        rmse_all = float(all_row["rmse"])
        ref_rmse_all = float(all_row["ref_rmse"])
        delta_all = float(all_row["delta"])
        assert abs(delta_all - (rmse_all - ref_rmse_all)) <= lc.EXACT

        expected_file_rmse, tol = _stored_file_rmse(m["job"], m["stage"], m["test_rmse"])
        assert abs(rmse_all - expected_file_rmse) <= tol
        assert abs(ref_rmse_all - ref_expected_rmse) <= lc.EXACT
        assert abs(delta_all - (expected_file_rmse - ref_expected_rmse)) <= lc.EXACT
        # approaches.csv has the RMSE before the predictions were rounded to 4 decimals (jsonl finals)
        approaches_tol = lc.EXACT if predictions.source_kind(m["job"], m["stage"], "test") == "npy" else lc.ROUNDED
        assert abs(delta_all - (m["test_rmse"] - ref["member"]["test_rmse"])) <= approaches_tol

        n_cells_all = int(all_row["n_cells"])
        assert sum(int(r["n_cells"]) for r in q_rows) == n_cells_all
        rebuilt_set = math.sqrt(sum(int(r["n_cells"]) * (float(r["rmse"]) ** 2) for r in q_rows) / n_cells_all)
        rebuilt_ref = math.sqrt(sum(int(r["n_cells"]) * (float(r["ref_rmse"]) ** 2) for r in q_rows) / n_cells_all)
        assert abs(rebuilt_set - rmse_all) <= lc.EXACT
        assert abs(rebuilt_ref - ref_rmse_all) <= lc.EXACT

        for r in [all_row, *q_rows]:
            rmse_r = float(r["rmse"])
            ref_r = float(r["ref_rmse"])
            delta_r = float(r["delta"])
            lo_r = float(r["delta_lo"])
            hi_r = float(r["delta_hi"])
            g_share = float(r["share_galaxies_lower_error"])
            b_share = float(r["share_resamples_below_zero"])
            assert abs(delta_r - (rmse_r - ref_r)) <= lc.EXACT
            assert lo_r <= hi_r
            assert 0.0 <= g_share <= 1.0
            assert 0.0 <= b_share <= 1.0
            assert r["verdict"] == lv.verdict(lo_r, hi_r)
            assert r["questions_better"] == ""
            assert r["questions_worse"] == ""
            assert r["questions_not_separated"] == ""

        # the reference against itself
        if key == (ref["job"], ref["stage"]):
            for r in [all_row, *q_rows]:
                assert float(r["delta"]) == 0.0
                assert float(r["delta_lo"]) == 0.0
                assert float(r["delta_hi"]) == 0.0
                assert float(r["share_galaxies_lower_error"]) == 0.0
                assert float(r["share_resamples_below_zero"]) == 0.0
                assert r["verdict"] == "not separated"
            assert (
                int(count_row["questions_better"]),
                int(count_row["questions_worse"]),
                int(count_row["questions_not_separated"]),
            ) == (0, 0, len(lv.QUESTIONS))

        qb = int(count_row["questions_better"])
        qw = int(count_row["questions_worse"])
        qn = int(count_row["questions_not_separated"])
        assert qb == sum(1 for r in q_rows if r["verdict"] == "better")
        assert qw == sum(1 for r in q_rows if r["verdict"] == "worse")
        assert qn == sum(1 for r in q_rows if r["verdict"] == "not separated")
        assert qb + qw + qn == len(lv.QUESTIONS)
        assert count_row["rmse"] == "" and count_row["delta"] == "" and count_row["verdict"] == ""

    assert seen_reps == all_reps


def test_real_table_rebuilds_identically_and_matches_bootstrap_paired_rmse(tmp_path):
    labels = lc.load_test_labels()
    if labels is None or not TABLE_PATH.exists():
        pytest.skip("GZ2_DIR not set or table not present")

    rebuilt_rows = lv.build(labels=labels)
    rebuilt_path = lc.write_csv(lv.TABLE_NAME, lv.COLUMNS, rebuilt_rows, tables_dir=tmp_path)
    assert rebuilt_path.read_bytes() == TABLE_PATH.read_bytes()

    # one comparison checked against the shared bootstrap function
    ref_err = lc.per_galaxy_errors("baseline", "recomputed_bn_best", labels=labels)
    cand_err = lc.per_galaxy_errors("cnn-search-repeat", "f_bestval_kept", labels=labels)
    direct_all = lc.bootstrap_paired_rmse(cand_err["sq"], ref_err["sq"], ref_err["cells"])
    q0 = lv.QUESTIONS[0]
    direct_q0 = lc.bootstrap_paired_rmse(
        cand_err["per_question"][q0][0],
        ref_err["per_question"][q0][0],
        ref_err["per_question"][q0][1],
    )

    by = {(r["job"], r["stage"], r["question"]): r for r in rebuilt_rows}
    row_all = by[("cnn-search-repeat", "f_bestval_kept", "all")]
    row_q0 = by[("cnn-search-repeat", "f_bestval_kept", q0)]
    for row, direct in ((row_all, direct_all), (row_q0, direct_q0)):
        assert abs(row["delta"] - direct["delta"]) <= 1e-15
        assert abs(row["delta_lo"] - direct["delta_lo"]) <= 1e-15
        assert abs(row["delta_hi"] - direct["delta_hi"]) <= 1e-15
        assert abs(row["share_resamples_below_zero"] - direct["share_below_zero"]) <= 1e-15
