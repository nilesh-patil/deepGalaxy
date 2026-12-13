"""Tests of search/ladder_disagreement.py on made-up predictions and, where present, on the stored tables."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from search import analyses, ladder_common as lc, ladder_disagreement as ld, predictions
from vlm.data import N_ANSWERS, QUESTIONS, QUESTION_SLICES
from vlm.score import score

REPO = Path(__file__).resolve().parent.parent
TABLES = REPO / "results" / "tables"


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _synthetic_fixture(n_gal: int = 160, seed: int = 11):
    rng = np.random.default_rng(seed)
    ids = [f"gal_{i:04d}" for i in range(n_gal)]
    targets = np.full((n_gal, N_ANSWERS), np.nan, dtype=np.float32)
    votes = rng.integers(0, 30, size=(n_gal, len(QUESTION_SLICES))).astype(np.int32)
    votes[:, 0] = rng.choice([15, 25, 45], size=n_gal, p=[0.1, 0.3, 0.6])
    for j, sl in enumerate(QUESTION_SLICES.values()):
        k = sl.stop - sl.start
        probs = rng.dirichlet(np.ones(k), size=n_gal)
        for i in range(n_gal):
            if votes[i, j] >= 1:
                targets[i, sl] = (rng.multinomial(int(votes[i, j]), probs[i]) / votes[i, j]).astype(np.float32)
    # one clear leader per first-question answer, then an exact tie
    sl0 = QUESTION_SLICES["smooth-or-featured"]
    targets[0, sl0] = np.array([0.8, 0.1, 0.1], dtype=np.float32)
    targets[1, sl0] = np.array([0.1, 0.8, 0.1], dtype=np.float32)
    targets[2, sl0] = np.array([0.1, 0.1, 0.8], dtype=np.float32)
    targets[3, sl0] = np.array([0.5, 0.5, 0.0], dtype=np.float32)

    base = np.where(np.isfinite(targets), targets, 0.25)
    pred_2018 = np.clip(base + rng.normal(0.0, 0.14, size=targets.shape), 0.0, 1.0)
    pred_good = np.clip(base + rng.normal(0.0, 0.07, size=targets.shape), 0.0, 1.0)
    pred_weak = np.clip(base + rng.normal(0.0, 0.25, size=targets.shape), 0.0, 1.0)
    pred_weak[0, :3] = np.nan  # unparsed values on the first question

    reps = [
        {
            "rung": "network_2018",
            "kind": lc.WHOLE_RUNG,
            "validation_set": lc.VAL_300,
            "job": "syn_2018",
            "stage": "f",
            "model": "syn_2018",
            "member": {},
        },
        {
            "rung": "agent_networks",
            "kind": lc.WHOLE_RUNG,
            "validation_set": lc.VAL_POOL,
            "job": "syn_good",
            "stage": "f",
            "model": "syn_good",
            "member": {},
        },
        {
            "rung": "vlm_plain_prompt",
            "kind": lc.WHOLE_RUNG,
            "validation_set": lc.VAL_300,
            "job": "syn_weak",
            "stage": "o",
            "model": "syn_weak",
            "member": {},
        },
        {
            "rung": "fine_tuned",
            "kind": "image_encoder_head",
            "validation_set": lc.VAL_POOL,
            "job": "syn_good",
            "stage": "f",
            "model": "syn_good",
            "member": {},
        },
        {
            "rung": "fine_tuned",
            "kind": lc.WHOLE_RUNG,
            "validation_set": lc.VAL_POOL,
            "job": "syn_good",
            "stage": "f",
            "model": "syn_good",
            "member": {},
        },
    ]

    preds = {
        ("syn_2018", "f"): pred_2018,
        ("syn_good", "f"): pred_good,
        ("syn_weak", "o"): pred_weak,
    }
    bundle = {}
    for key, pred in preds.items():
        err = lc.per_galaxy_errors_from_arrays(pred, targets, votes)
        p_filled, _, _, _ = lc.scored_cells(pred, targets, votes)
        per_gal = err["sq"] / err["cells"]
        bundle[key] = {
            "sq": err["sq"],
            "cells": err["cells"],
            "per_gal": per_gal,
            "pooled_mse": float(np.sum(err["cells"] * per_gal) / np.sum(err["cells"])),
            "rmse": err["rmse"],
            "recorded_rmse": err["rmse"],
            "pred_q0": p_filled[:, sl0].copy(),
            "q0_unparsed": ~np.isfinite(pred[:, sl0]),
        }
    return reps, bundle, preds, (ids, targets, votes)


def test_rank_correlation_and_worst_tenth_helpers():
    x = np.array([0.3, 0.1, 0.3, 0.2, 0.1, 0.5])
    assert np.allclose(ld.average_ranks(x), analyses.rankdata(x), atol=0, rtol=0)
    assert ld.spearman_rank_correlation(x, x) == 1.0
    assert abs(ld.spearman_rank_correlation(x, -x) - (-1.0)) <= 1e-12
    assert abs(ld.spearman_rank_correlation(x, np.exp(x)) - 1.0) <= 1e-12
    assert math.isnan(ld.spearman_rank_correlation(np.ones(5), x[:5]))

    # ties go to the smaller galaxy id
    err = np.array([0.2, 0.5, 0.5, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    ids = [f"g_{i:02d}" for i in range(len(err))]
    # ceil(0.1 * 11) = 2 of the three values at 0.5
    idx = ld.worst_tenth_indices(err, ids)
    assert idx.tolist() == [1, 2]
    # with the ids of the tied entries reversed: id_a (index 3), id_b (index 2)
    ids_rev = list(ids)
    ids_rev[1], ids_rev[2], ids_rev[3] = "id_c", "id_b", "id_a"
    idx_rev = ld.worst_tenth_indices(err, ids_rev)
    assert idx_rev.tolist() == [3, 2]


def test_batched_bootstrap_matches_ladder_common():
    rng = np.random.default_rng(7)
    n_gal = 200
    num = rng.random((n_gal, 3))
    den = np.ones((n_gal, 3), dtype=np.float64)
    den[:, 1] = (rng.random(n_gal) > 0.4).astype(np.float64)
    den[:, 2] = rng.integers(5, 30, size=n_gal).astype(np.float64)

    pts, boot, undrawn = ld.bootstrap_weighted_mean_matrix(num, den, n=300, seed=5)
    assert undrawn.tolist() == [0, 0, 0]
    for j in range(3):
        ref = lc.bootstrap_weighted_mean(num[:, j], None if j == 0 else den[:, j], n=300, seed=5)
        lo, hi = ld._ci(boot[:, j])
        assert abs(float(pts[j]) - ref["value"]) <= 1e-15
        assert abs(lo - ref["lo"]) <= 1e-14
        assert abs(hi - ref["hi"]) <= 1e-14


def test_synthetic_tables_identities_and_byte_identical_rebuilds(tmp_path):
    reps, bundle, preds, labels = _synthetic_fixture()
    ids, targets, votes = labels
    id_set = set(ids)

    # the cell-weighted mean of the per-galaxy errors is the squared RMSE of the scorer
    for key, pred in preds.items():
        off_rmse = score(pred, targets, votes)["rmse"]
        b = bundle[key]
        weighted_avg = float(np.sum(b["cells"] * b["per_gal"]) / np.sum(b["cells"]))
        assert abs(weighted_avg - off_rmse * off_rmse) <= 1e-9

    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    paths1 = ld.build_tables_from_bundle(reps, bundle, labels, tables_dir=d1, n_resamples=200, seed=0)
    paths2 = ld.build_tables_from_bundle(reps, bundle, labels, tables_dir=d2, n_resamples=200, seed=0)

    assert [p.name for p in paths1] == [
        "ladder_disagreement.csv",
        "ladder_by_galaxy_kind.csv",
        "ladder_examples.csv",
    ]
    for p1, p2 in zip(paths1, paths2):
        assert p1.read_bytes() == p2.read_bytes()

    # ladder_disagreement.csv
    cols1, rows1 = _read_csv(d1 / "ladder_disagreement.csv")
    assert cols1 == ld.DISAGREEMENT_COLUMNS
    assert len(rows1) == len(reps) * len(reps)
    expected_pairs = [
        (ra["rung"], ra["kind"], ra["validation_set"], rb["rung"], rb["kind"], rb["validation_set"])
        for ra in reps
        for rb in reps
    ]
    got_pairs = [
        (r["rung_a"], r["kind_a"], r["validation_set_a"], r["rung_b"], r["kind_b"], r["validation_set_b"])
        for r in rows1
    ]
    assert got_pairs == expected_pairs

    by_pair = {p: r for p, r in zip(got_pairs, rows1)}
    for ra in reps:
        k_self = (ra["rung"], ra["kind"], ra["validation_set"], ra["rung"], ra["kind"], ra["validation_set"])
        rs = by_pair[k_self]
        assert float(rs["share_a_lower"]) == 0.5
        assert float(rs["share_a_lower_lo"]) == 0.5
        assert float(rs["share_a_lower_hi"]) == 0.5
        assert int(rs["n_tied"]) == len(ids)
        assert float(rs["rank_correlation"]) == 1.0
        assert float(rs["worst_tenth_overlap"]) == 1.0
        assert int(rs["n_clearly_better"]) == 0
        assert int(rs["n_clearly_worse"]) == 0

    for ra in reps:
        for rb in reps:
            kab = (ra["rung"], ra["kind"], ra["validation_set"], rb["rung"], rb["kind"], rb["validation_set"])
            kba = (rb["rung"], rb["kind"], rb["validation_set"], ra["rung"], ra["kind"], ra["validation_set"])
            rab, rba = by_pair[kab], by_pair[kba]
            assert abs(float(rab["share_a_lower"]) + float(rba["share_a_lower"]) - 1.0) <= 1e-12
            assert int(rab["n_a_strictly_lower"]) + int(rab["n_tied"]) + int(rab["n_b_strictly_lower"]) == len(ids)
            assert int(rab["n_clearly_better"]) == int(rba["n_clearly_worse"])
            assert abs(float(rab["rank_correlation"]) - float(rba["rank_correlation"])) <= 1e-12
            assert abs(float(rab["worst_tenth_overlap"]) - float(rba["worst_tenth_overlap"])) <= 1e-12
            assert float(rab["share_a_lower_lo"]) <= float(rab["share_a_lower"]) <= float(rab["share_a_lower_hi"])
            assert rab["decided_after_test_scores_seen"] == "yes"
            assert rab["protocol"] == lc.PROTOCOL

    # ladder_by_galaxy_kind.csv
    cols2, rows2 = _read_csv(d1 / "ladder_by_galaxy_kind.csv")
    assert cols2 == ld.BY_GALAXY_KIND_COLUMNS
    for split_by in ("vote_count_bin", "first_question_majority"):
        sub = [r for r in rows2 if r["split_by"] == split_by and r["rung"] == "network_2018"]
        assert sum(int(r["n_galaxies"]) for r in sub) == len(ids)
        for r in sub:
            assert float(r["delta_vs_2018"]) == 0.0
            assert float(r["delta_vs_2018_lo"]) == 0.0
            assert float(r["delta_vs_2018_hi"]) == 0.0
    for r in rows2:
        assert float(r["mean_per_galaxy_error_lo"]) <= float(r["mean_per_galaxy_error"]) <= float(r["mean_per_galaxy_error_hi"])
        assert float(r["pooled_mse_lo"]) <= float(r["pooled_mse"]) <= float(r["pooled_mse_hi"])
        assert float(r["pooled_rmse_lo"]) <= float(r["pooled_rmse"]) <= float(r["pooled_rmse_hi"])
        assert r["decided_after_test_scores_seen"] == "yes"
        assert r["protocol"] == lc.PROTOCOL

    # ladder_examples.csv
    cols3, rows3 = _read_csv(d1 / "ladder_examples.csv")
    assert cols3 == ld.EXAMPLES_COLUMNS
    non_2018 = [r for r in reps if r["rung"] != "network_2018"]
    assert len(rows3) == len(non_2018) * 2 * ld.N_EXAMPLES_PER_DIRECTION
    assert all("image" not in c and "path" not in c for c in cols3)
    for r in rows3:
        assert r["galaxy_id"] in id_set
        assert "/" not in r["galaxy_id"]
        assert r["decided_after_test_scores_seen"] == "yes"
        assert r["protocol"] == lc.PROTOCOL
    for rep in non_2018:
        for direction in ("better_than_2018", "worse_than_2018"):
            sub = [
                r
                for r in rows3
                if (r["rung"], r["kind"], r["validation_set"], r["direction"])
                == (rep["rung"], rep["kind"], rep["validation_set"], direction)
            ]
            assert [int(r["rank"]) for r in sub] == list(range(1, ld.N_EXAMPLES_PER_DIRECTION + 1))
            gaps = [
                float(r["error_2018"]) - float(r["error_rep"])
                if direction == "better_than_2018"
                else float(r["error_rep"]) - float(r["error_2018"])
                for r in sub
            ]
            keys = [(-g, r["galaxy_id"]) for g, r in zip(gaps, sub)]
            assert keys == sorted(keys)


def test_real_per_galaxy_errors_average_back_to_stored_rmse_squared():
    if not (TABLES / "approaches.csv").exists():
        pytest.skip("no results/ in this checkout")
    labels = lc.load_test_labels()
    if labels is None:
        pytest.skip("GZ2_DIR is not set")

    reps = lc.representatives(include_kinds=True)
    bundle = ld._load_representative_bundle(reps, labels)
    for rep in reps:
        key = (rep["job"], rep["stage"])
        b = bundle[key]
        weighted_mse = float(np.sum(b["cells"] * b["per_gal"]) / np.sum(b["cells"]))
        assert abs(weighted_mse - b["rmse"] ** 2) <= 1e-9
        # float32 files also reproduce the recorded test RMSE
        if predictions.source_kind(rep["job"], rep["stage"], "test") == "npy":
            assert abs(weighted_mse - float(rep["member"]["test_rmse"]) ** 2) <= 1e-9


def test_real_tables_schema_order_membership_and_self_pairs():
    dis_path = TABLES / "ladder_disagreement.csv"
    kind_path = TABLES / "ladder_by_galaxy_kind.csv"
    ex_path = TABLES / "ladder_examples.csv"
    if not (dis_path.exists() and kind_path.exists() and ex_path.exists()):
        pytest.skip("ladder disagreement tables not built yet")

    reps = lc.representatives(include_kinds=True)
    full_test_ids = set(predictions.ids("test"))

    # ladder_disagreement.csv
    cols1, rows1 = _read_csv(dis_path)
    assert cols1 == ld.DISAGREEMENT_COLUMNS
    assert len(rows1) == len(reps) * len(reps)
    expected_pairs = [
        (ra["rung"], ra["kind"], ra["validation_set"], rb["rung"], rb["kind"], rb["validation_set"])
        for ra in reps
        for rb in reps
    ]
    got_pairs = [
        (r["rung_a"], r["kind_a"], r["validation_set_a"], r["rung_b"], r["kind_b"], r["validation_set_b"])
        for r in rows1
    ]
    assert got_pairs == expected_pairs

    by_pair = {p: r for p, r in zip(got_pairs, rows1)}
    for ra in reps:
        ks = (ra["rung"], ra["kind"], ra["validation_set"], ra["rung"], ra["kind"], ra["validation_set"])
        rs = by_pair[ks]
        assert float(rs["share_a_lower"]) == 0.5
        assert float(rs["share_a_lower_lo"]) == 0.5
        assert float(rs["share_a_lower_hi"]) == 0.5
        assert float(rs["rank_correlation"]) == 1.0
        assert float(rs["worst_tenth_overlap"]) == 1.0
        assert int(rs["n_clearly_better"]) == 0
        assert int(rs["n_clearly_worse"]) == 0
        assert int(rs["n_galaxies"]) == len(full_test_ids)
        assert rs["decided_after_test_scores_seen"] == "yes"
        assert rs["protocol"] == lc.PROTOCOL

    # ladder_by_galaxy_kind.csv
    cols2, rows2 = _read_csv(kind_path)
    assert cols2 == ld.BY_GALAXY_KIND_COLUMNS
    expected_vote_bins = [b[0] for b in analyses.N_BINS]
    expected_q0 = list(QUESTIONS["smooth-or-featured"])
    for split_by, allowed in (("vote_count_bin", expected_vote_bins), ("first_question_majority", expected_q0)):
        sub = [r for r in rows2 if r["split_by"] == split_by and r["rung"] == "network_2018"]
        groups_seen = [r["group"] for r in sub]
        assert groups_seen == [g for g in allowed if g in groups_seen]
        assert sum(int(r["n_galaxies"]) for r in sub) == len(full_test_ids)
    assert len(rows2) == len(reps) * (
        len({r["group"] for r in rows2 if r["split_by"] == "vote_count_bin"})
        + len({r["group"] for r in rows2 if r["split_by"] == "first_question_majority"})
    )
    assert all(r["decided_after_test_scores_seen"] == "yes" and r["protocol"] == lc.PROTOCOL for r in rows2)

    # ladder_examples.csv
    cols3, rows3 = _read_csv(ex_path)
    assert cols3 == ld.EXAMPLES_COLUMNS
    non_2018 = [r for r in reps if r["rung"] != "network_2018"]
    assert len(rows3) == len(non_2018) * 2 * ld.N_EXAMPLES_PER_DIRECTION
    assert all("image" not in c and "path" not in c for c in cols3)
    for r in rows3:
        assert r["galaxy_id"] in full_test_ids
        assert "/" not in r["galaxy_id"]
        assert r["decided_after_test_scores_seen"] == "yes"
        assert r["protocol"] == lc.PROTOCOL


def test_real_tables_rebuild_identically_twice(tmp_path):
    if not (TABLES / "approaches.csv").exists():
        pytest.skip("no results/ in this checkout")
    labels = lc.load_test_labels()
    if labels is None:
        pytest.skip("GZ2_DIR is not set")

    # two quick builds must agree, and the full one must reproduce results/tables
    reps = lc.representatives(include_kinds=True)
    bundle = ld._load_representative_bundle(reps, labels)

    d1 = tmp_path / "twice_a"
    d2 = tmp_path / "twice_b"
    p1 = ld.build_tables_from_bundle(reps, bundle, labels, tables_dir=d1, n_resamples=200, seed=0)
    p2 = ld.build_tables_from_bundle(reps, bundle, labels, tables_dir=d2, n_resamples=200, seed=0)
    for a, b in zip(p1, p2):
        assert a.read_bytes() == b.read_bytes()

    if (TABLES / "ladder_disagreement.csv").exists():
        d_full = tmp_path / "full"
        p_full = ld.build_tables_from_bundle(reps, bundle, labels, tables_dir=d_full, n_resamples=lc.N_RESAMPLES, seed=lc.SEED)
        for rebuilt in p_full:
            committed = TABLES / rebuilt.name
            assert rebuilt.read_bytes() == committed.read_bytes()
