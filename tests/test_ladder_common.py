"""Tests of search/ladder_common.py: rung membership, choice of representatives, errors and bootstrap."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from search import analysis, ladder_common as lc
from vlm.data import N_ANSWERS, QUESTION_SLICES
from vlm.score import score

REPO = Path(__file__).resolve().parent.parent


def test_membership_is_complete_and_exclusive():
    approaches_path = REPO / "results" / "tables" / "approaches.csv"
    if not approaches_path.exists():
        pytest.skip("no results/ in this checkout")
    with open(approaches_path, newline="") as fh:
        all_rows = list(csv.DictReader(fh))

    members = lc.load_members()
    excluded = [r for r in all_rows if lc.classify_approach(r["approach"]) is None]
    assert len(members) + len(excluded) == len(all_rows)
    assert {r["approach"] for r in excluded} == set(lc.EXCLUDED_APPROACHES)

    keys = [(m["job"], m["stage"]) for m in members]
    assert len(keys) == len(set(keys))
    assert {m["rung"] for m in members} == set(lc.RUNGS)
    for m in members:
        if m["rung"] == "fine_tuned":
            assert m["kind"] in lc.FINE_TUNED_KINDS
        else:
            assert m["kind"] == ""
    assert {m["kind"] for m in members if m["rung"] == "fine_tuned"} == set(lc.FINE_TUNED_KINDS)

    with pytest.raises(ValueError):
        lc.classify_approach("some unknown future approach")


def test_manifest_mapping_matches_full_test_rows():
    if not (REPO / "results" / "predictions" / "MANIFEST.csv").exists():
        pytest.skip("no results/ in this checkout")
    man = lc.prediction_manifest()
    members = lc.load_members()
    for m in members:
        pfile = lc.prediction_file(m["job"], m["stage"], "test", manifest=man)
        assert (pfile is not None) == m["has_full_test_predictions"]
        assert (pfile or "") == m["prediction_file"]
        assert (m["test_rmse"] is not None) == m["has_full_test_predictions"]
        if pfile is not None:
            assert pfile.startswith("results/predictions/")
            assert (REPO / pfile).exists()


def test_representatives_never_use_a_test_column():
    if not (REPO / "results" / "tables" / "approaches.csv").exists():
        pytest.skip("no results/ in this checkout")
    members = lc.load_members()
    baseline = lc.representatives(members, include_kinds=True)

    # the choice must not change without the test columns
    stripped = []
    for m in members:
        clean = {
            k: v
            for k, v in m.items()
            if k not in ("test_rmse", "test_subset_rmse", "constant_answer_rmse", "collapsed_to_constant")
        }
        stripped.append(clean)
    without_test = lc.representatives(stripped, include_kinds=True)
    assert [(r["rung"], r["kind"], r["validation_set"], r["job"], r["stage"], r["reason"]) for r in without_test] == [
        (r["rung"], r["kind"], r["validation_set"], r["job"], r["stage"], r["reason"]) for r in baseline
    ]

    # nor with absurd test scores
    scrambled = [dict(m, test_rmse=0.001 if i % 2 else 999.0, test_subset_rmse=999.0) for i, m in enumerate(members)]
    with_scrambled = lc.representatives(scrambled, include_kinds=True)
    assert [(r["rung"], r["kind"], r["validation_set"], r["job"], r["stage"]) for r in with_scrambled] == [
        (r["rung"], r["kind"], r["validation_set"], r["job"], r["stage"]) for r in baseline
    ]

    # the current representatives
    by = {(r["rung"], r["kind"], r["validation_set"]): (r["job"], r["stage"]) for r in baseline}
    assert by[("network_2018", "all", lc.VAL_300)] == ("baseline", "recomputed_bn_best")
    assert by[("agent_networks", "all", lc.VAL_300)] == ("cnn-search", "f")
    assert by[("agent_networks", "all", lc.VAL_POOL)] == ("cnn-search-repeat", "f_bestval_kept")
    assert by[("vlm_plain_prompt", "all", lc.VAL_300)] == ("gemma4-e2b", "o")
    assert by[("vlm_optimised_prompt", "all", lc.VAL_300)] == ("qwen35-9b", "d")
    assert by[("vlm_prompt_program", "all", lc.VAL_300)] == ("qwen35-08b", "p")
    assert by[("fine_tuned", "image_encoder_head", lc.VAL_300)] == ("enc-siglip2", "f")
    assert by[("fine_tuned", "image_encoder_head", lc.VAL_POOL)] == ("enc-dinov3", "f_bestval_kept")
    assert by[("fine_tuned", "vlm_head", lc.VAL_300)] == ("lfm25-vl-16b", "f")
    assert by[("fine_tuned", "vlm_adapter_prompt", lc.VAL_300)] == ("qwen35-2b", "b")
    assert by[("fine_tuned", "vlm_text_search", lc.VAL_POOL)] == ("qwen35-2b", "t")
    assert by[("fine_tuned", "all", lc.VAL_300)] == ("lfm25-vl-16b", "f")
    assert by[("fine_tuned", "all", lc.VAL_POOL)] == ("enc-dinov3", "f_bestval_kept")


def test_representative_rule_on_synthetic_rows():
    rows = [
        # superseded
        {
            "rung": "vlm_prompt_program", "kind": "", "job": "m0", "stage": "p_superseded", "model": "m0",
            "variant": "superseded", "val_rmse": 0.10, "validation_set": lc.VAL_300,
            "has_full_test_predictions": True, "is_superseded": True, "prediction_encoding": "",
        },
        # no full-test predictions
        {
            "rung": "vlm_prompt_program", "kind": "", "job": "m1", "stage": "f20", "model": "m1",
            "variant": "20m", "val_rmse": 0.15, "validation_set": lc.VAL_300,
            "has_full_test_predictions": False, "is_superseded": False, "prediction_encoding": "",
        },
        # better on validation, worse on test: wins
        {
            "rung": "vlm_prompt_program", "kind": "", "job": "m2", "stage": "p", "model": "m2",
            "variant": "winner", "val_rmse": 0.25, "validation_set": lc.VAL_300, "test_rmse": 0.99,
            "has_full_test_predictions": True, "is_superseded": False, "prediction_encoding": "",
        },
        # worse on validation, better on test: loses
        {
            "rung": "vlm_prompt_program", "kind": "", "job": "m3", "stage": "p", "model": "m3",
            "variant": "runner_up", "val_rmse": 0.26, "validation_set": lc.VAL_300, "test_rmse": 0.01,
            "has_full_test_predictions": True, "is_superseded": False, "prediction_encoding": "",
        },
        # second validation set, a tie between a row and an alias with the same weights
        {
            "rung": "vlm_prompt_program", "kind": "", "job": "m4", "stage": "t_last", "model": "m4",
            "variant": "last", "val_rmse": 0.20, "validation_set": lc.VAL_POOL,
            "has_full_test_predictions": True, "is_superseded": False, "prediction_encoding": "same as m4/t_kept.test.npz",
        },
        {
            "rung": "vlm_prompt_program", "kind": "", "job": "m4", "stage": "t_kept", "model": "m4",
            "variant": "kept", "val_rmse": 0.20, "validation_set": lc.VAL_POOL,
            "has_full_test_predictions": True, "is_superseded": False, "prediction_encoding": "float32, bytes shuffled",
        },
    ]
    reps = lc.representatives(rows, include_kinds=True)
    assert len(reps) == 2
    assert (reps[0]["validation_set"], reps[0]["job"], reps[0]["stage"]) == (lc.VAL_300, "m2", "p")
    assert (reps[1]["validation_set"], reps[1]["job"], reps[1]["stage"]) == (lc.VAL_POOL, "m4", "t_kept")
    assert "identical weights" in reps[1]["reason"]


def test_per_galaxy_errors_reproduce_frozen_scorer_and_bootstrap_helpers():
    rng = np.random.default_rng(42)
    n_gal = 120
    targets = rng.random((n_gal, N_ANSWERS)).astype(np.float32)
    votes = rng.integers(0, 25, size=(n_gal, len(QUESTION_SLICES))).astype(np.int32)
    votes[:, 0] = rng.integers(1, 25, size=n_gal)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        targets[votes[:, j] == 0, sl] = np.nan

    pred_a = rng.uniform(-0.2, 1.2, size=(n_gal, N_ANSWERS))
    pred_a[0, :3] = np.nan
    pred_b = np.clip(targets + rng.normal(0, 0.08, size=(n_gal, N_ANSWERS)), 0.0, 1.0)
    pred_b[~np.isfinite(pred_b)] = 0.5

    ea = lc.per_galaxy_errors_from_arrays(pred_a, targets, votes)
    eb = lc.per_galaxy_errors_from_arrays(pred_b, targets, votes)
    off_a = score(pred_a, targets, votes)
    assert abs(ea["rmse"] - off_a["rmse"]) <= 1e-12
    assert abs(np.sqrt(ea["sq"].sum() / ea["cells"].sum()) - off_a["rmse"]) <= 1e-12
    for q in QUESTION_SLICES:
        sq_q, cells_q = ea["per_question"][q]
        assert abs(np.sqrt(sq_q.sum() / cells_q.sum()) - off_a["rmse_per_question"][q]) <= 1e-12
    assert np.array_equal(ea["cells"], eb["cells"])

    b1 = lc.bootstrap_rmse(ea["sq"], ea["cells"], n=400, seed=0)
    b2 = lc.bootstrap_rmse(ea["sq"], ea["cells"], n=400, seed=0)
    assert b1 == b2
    assert b1["rmse_lo"] <= b1["rmse"] <= b1["rmse_hi"]

    paired = lc.bootstrap_paired_rmse(ea["sq"], eb["sq"], ea["cells"], n=400, seed=0)
    ref = analysis.paired_bootstrap(pred_a, pred_b, targets, votes, n=400, seed=0)
    assert abs(paired["delta"] - ref["delta"]) <= 1e-15
    assert abs(paired["delta_lo"] - ref["low"]) <= 1e-15
    assert abs(paired["delta_hi"] - ref["high"]) <= 1e-15
    assert abs(paired["share_below_zero"] - ref["share_below_zero"]) <= 1e-15

    wm = lc.bootstrap_weighted_mean(ea["sq"], ea["cells"], n=50, seed=7)
    assert abs(wm["value"] - ea["sq"].sum() / ea["cells"].sum()) <= 1e-15
    assert wm["lo"] <= wm["value"] <= wm["hi"]


def test_real_representative_predictions_reproduce_stored_rmse():
    labels = lc.load_test_labels()
    if labels is None:
        pytest.skip("GZ2_DIR is not set")
    reps = lc.representatives(include_kinds=True)
    checked = set()
    for r in reps:
        key = (r["job"], r["stage"])
        if key in checked:
            continue
        checked.add(key)
        err = lc.per_galaxy_errors(r["job"], r["stage"], labels=labels)
        assert abs(np.sqrt(err["sq"].sum() / err["cells"].sum()) - err["rmse"]) <= lc.EXACT
        assert len(err["per_question"]) == len(QUESTION_SLICES)
    # a wrong recorded RMSE must fail
    first = reps[0]
    with pytest.raises(AssertionError):
        lc.load_verified_predictions(first["job"], first["stage"], recorded_rmse=0.999999, labels=labels)
