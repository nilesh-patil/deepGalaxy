"""search/ladder_detail.py and its six tables, on synthetic data and on the files in results/tables/. Tests on real
tables are skipped if a table is missing, the rebuild also without GZ2_DIR.
"""

from __future__ import annotations

import ast
import csv
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from search import (
    analyses,
    approaches,
    ladder_common as lc,
    ladder_detail as ldet,
    ladder_disagreement as ld,
    ladder_vs_2018 as lv,
    predictions,
)
from vlm.data import ANSWER_KEYS, N_ANSWERS, QUESTIONS, QUESTION_SLICES

REPO = Path(__file__).resolve().parent.parent
TABLES = REPO / "results" / "tables"
JOBS = REPO / "results" / "jobs"

DETAIL_TABLES = (
    "ladder_kind_by_votes.csv",
    "ladder_pairs.csv",
    "ladder_decomposition.csv",
    "ladder_question_by_kind.csv",
    "ladder_examples_questions.csv",
    "ladder_throughput.csv",
)


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _synthetic_fixture(n_gal: int = 180, seed: int = 19):
    rng = np.random.default_rng(seed)
    ids = [f"gal_{i:04d}" for i in range(n_gal)]
    targets = np.full((n_gal, N_ANSWERS), np.nan, dtype=np.float32)
    votes = rng.integers(0, 30, size=(n_gal, len(QUESTION_SLICES))).astype(np.int32)
    votes[:, 0] = rng.choice([15, 25, 45], size=n_gal, p=[0.05, 0.35, 0.60])
    # cells with n = 1 and with n >= 2 for every question
    for j in range(1, len(QUESTION_SLICES)):
        votes[:10, j] = 1
        votes[10:40, j] = rng.integers(2, 20, size=30)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        k = sl.stop - sl.start
        probs = rng.dirichlet(np.ones(k), size=n_gal)
        for i in range(n_gal):
            if votes[i, j] >= 1:
                targets[i, sl] = (rng.multinomial(int(votes[i, j]), probs[i]) / votes[i, j]).astype(np.float32)

    sl0 = QUESTION_SLICES["smooth-or-featured"]
    targets[0, sl0] = np.array([0.85, 0.10, 0.05], dtype=np.float32)
    targets[1, sl0] = np.array([0.10, 0.85, 0.05], dtype=np.float32)
    targets[2, sl0] = np.array([0.05, 0.05, 0.90], dtype=np.float32)
    targets[3, sl0] = np.array([0.50, 0.50, 0.00], dtype=np.float32)

    base = np.where(np.isfinite(targets), targets.astype(np.float64), 0.25)
    pred_2018 = np.clip(base + rng.normal(0.0, 0.14, size=targets.shape), 0.0, 1.0)
    pred_good = np.clip(base + rng.normal(0.0, 0.07, size=targets.shape), 0.0, 1.0)
    pred_weak = np.clip(base + rng.normal(0.0, 0.24, size=targets.shape), 0.0, 1.0)
    pred_weak[0, :3] = np.nan
    pred_mean = np.tile(np.nanmean(targets.astype(np.float64), axis=0), (n_gal, 1))

    reps = [
        {
            "rung": "network_2018",
            "kind": lc.WHOLE_RUNG,
            "validation_set": lc.VAL_300,
            "job": "syn_2018",
            "stage": "recomputed_bn_best",
            "model": "syn_2018",
            "member": {"row_decided_after_test_scores_seen": "no", "collapsed_to_constant": False},
        },
        {
            "rung": "agent_networks",
            "kind": lc.WHOLE_RUNG,
            "validation_set": lc.VAL_POOL,
            "job": "syn-repeat",
            "stage": "f_bestval_kept",
            "model": "syn_good",
            "member": {"row_decided_after_test_scores_seen": "yes", "collapsed_to_constant": False},
        },
        {
            "rung": "vlm_plain_prompt",
            "kind": lc.WHOLE_RUNG,
            "validation_set": lc.VAL_300,
            "job": "syn_weak",
            "stage": "o",
            "model": "syn_weak",
            "member": {"row_decided_after_test_scores_seen": "no", "collapsed_to_constant": False},
        },
        {
            "rung": "fine_tuned",
            "kind": "image_encoder_head",
            "validation_set": lc.VAL_POOL,
            "job": "syn-repeat",
            "stage": "f_bestval_kept",
            "model": "syn_good",
            "member": {"row_decided_after_test_scores_seen": "yes", "collapsed_to_constant": False},
        },
    ]

    preds = {
        ("syn_2018", "recomputed_bn_best"): pred_2018,
        ("syn-repeat", "f_bestval_kept"): pred_good,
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
            "per_question": err["per_question"],
            "rmse_per_question": err["rmse_per_question"],
            "pred_filled": p_filled,
            "unparsed": ~np.isfinite(pred),
            "pred_q0": p_filled[:, sl0].copy(),
            "q0_unparsed": ~np.isfinite(pred[:, sl0]),
        }

    # rows of ladder_examples.csv from its own builder
    _, majority_labels = ld._galaxy_groups(targets, votes)
    ref_2018 = ld._find_2018_representative(reps)
    examples_rows = ld._build_examples_rows(
        reps, bundle, ids, targets, votes, majority_labels, ref_2018, n_per_direction=4
    )
    # strings, as if read from the CSV
    examples_csv_rows = [{k: str(v) for k, v in r.items()} for r in examples_rows]

    # the inputs in the form of search/analyses.py
    n_mat = np.empty((n_gal, N_ANSWERS), dtype=np.float64)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        n_mat[:, sl] = votes[:, j : j + 1]
    y64 = targets.astype(np.float64)
    asked = (n_mat >= 1) & np.isfinite(y64)
    alab = SimpleNamespace(
        ids=ids,
        y=y64,
        y32=targets,
        votes=votes.astype(np.int64),
        n=n_mat,
        asked=asked,
        split="test",
    )
    all_sets = [
        analyses.Set(j, s, "synthetic", "test", p, "stored predictions")
        for (j, s), p in preds.items()
    ] + [
        analyses.Set(*analyses.MEAN_PREDICTOR, "mean predictor", "test", pred_mean, "mean predictor")
    ]
    return reps, bundle, examples_csv_rows, all_sets, alab, (ids, targets, votes)


def test_pair_verdict_rule_and_zero_boundaries():
    assert ldet.pair_verdict(-0.02, -1e-12) == "first better"
    assert ldet.pair_verdict(-0.02, 0.0) == "not separated"
    assert ldet.pair_verdict(0.0, 0.02) == "not separated"
    assert ldet.pair_verdict(0.0, 0.0) == "not separated"
    assert ldet.pair_verdict(-0.004, 0.004) == "not separated"
    assert ldet.pair_verdict(1e-12, 0.02) == "second better"
    assert ldet.pair_verdict(float("nan"), 0.01) == "not separated"


def test_source_names_no_runs_path_outside_docstrings():
    """The rule of tests/test_results_only.py."""
    path = REPO / "search" / "ladder_detail.py"
    tree = ast.parse(path.read_text())
    docstrings = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        ):
            docstrings.add(id(node.body[0].value))
    runs_pat = re.compile(r"(?<![\w.])runs(/|$)")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            assert not runs_pat.search(node.value), f"line {node.lineno}: {node.value!r}"
        if isinstance(node, ast.Name):
            assert node.id != "RUNS"


def test_synthetic_detail_tables_identities_mirroring_and_determinism(tmp_path):
    reps, bundle, ex_rows, all_sets, alab, labels = _synthetic_fixture()
    ids, targets, votes = labels

    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    p1 = ldet.build_tables_from_preloaded(
        reps, [], bundle, labels, ex_rows, all_sets, alab,
        tables_dir=d1, n_resamples=200, seed=0, verify_earlier=False, include_throughput=False,
    )
    p2 = ldet.build_tables_from_preloaded(
        reps, [], bundle, labels, ex_rows, all_sets, alab,
        tables_dir=d2, n_resamples=200, seed=0, verify_earlier=False, include_throughput=False,
    )
    assert [p.name for p in p1] == list(DETAIL_TABLES[:5])
    for a, b in zip(p1, p2):
        assert a.read_bytes() == b.read_bytes()

    # kind_by_votes: the cells add up to the whole split
    cols_kbv, rows_kbv = _read_csv(d1 / "ladder_kind_by_votes.csv")
    assert cols_kbv == ldet.KIND_BY_VOTES_COLUMNS
    for rep in reps:
        sub = [
            r for r in rows_kbv
            if (r["rung"], r["kind"], r["validation_set"]) == (rep["rung"], rep["kind"], rep["validation_set"])
        ]
        assert sum(int(r["n_galaxies"]) for r in sub) == len(ids)
        b = bundle[(rep["job"], rep["stage"])]
        tot_cells = int(round(float(b["cells"].sum())))
        assert sum(int(r["n_cells"]) for r in sub) == tot_cells
        rebuilt_mse = sum(int(r["n_cells"]) * float(r["pooled_mse"]) for r in sub) / tot_cells
        assert abs(rebuilt_mse - b["pooled_mse"]) <= 1e-12
        rebuilt_mean = sum(int(r["n_galaxies"]) * float(r["mean_per_galaxy_error"]) for r in sub) / len(ids)
        assert abs(rebuilt_mean - float(b["per_gal"].mean())) <= 1e-12
        for r in sub:
            assert float(r["pooled_rmse_lo"]) <= float(r["pooled_rmse"]) <= float(r["pooled_rmse_hi"])
            assert r["decided_after_test_scores_seen"] == "yes"
            assert r["protocol"] == lc.PROTOCOL
            if rep["rung"] == "network_2018":
                assert float(r["delta_vs_2018"]) == 0.0
                assert float(r["delta_pooled_rmse_vs_2018"]) == 0.0

    # pairs: swapping a pair mirrors its numbers, and bootstrap_paired_rmse gives the same
    cols_p, rows_p = _read_csv(d1 / "ladder_pairs.csv")
    assert cols_p == ldet.PAIRS_COLUMNS
    unique, groups_by_key = ldet.unique_representatives(reps)
    assert len(rows_p) == len(unique) * (len(unique) - 1) // 2
    keys = [(r["job"], r["stage"]) for r in unique]
    boot = lc.resampled_rmse(np.stack([bundle[k]["sq"] for k in keys]), bundle[keys[0]]["cells"], n=200, seed=0)
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            ab = ldet.compare_representative_pair(
                unique[i], unique[j], bundle[keys[i]], bundle[keys[j]],
                boot[i], boot[j], groups_by_key=groups_by_key, n_resamples=200, seed=0,
            )
            ba = ldet.compare_representative_pair(
                unique[j], unique[i], bundle[keys[j]], bundle[keys[i]],
                boot[j], boot[i], groups_by_key=groups_by_key, n_resamples=200, seed=0,
            )
            assert abs(ab["delta"] + ba["delta"]) <= 1e-15
            assert abs(ab["delta_lo"] + ba["delta_hi"]) <= 1e-15
            assert abs(ab["delta_hi"] + ba["delta_lo"]) <= 1e-15
            assert abs(ab["share_first_lower"] + ba["share_first_lower"] - 1.0) <= 1e-15
            assert ab["fair_comparison"] == ba["fair_comparison"]
            flip = {"first better": "second better", "second better": "first better", "not separated": "not separated"}
            assert ba["verdict"] == flip[ab["verdict"]]

            direct = lc.bootstrap_paired_rmse(bundle[keys[i]]["sq"], bundle[keys[j]]["sq"], bundle[keys[0]]["cells"], n=200, seed=0)
            assert abs(ab["delta"] - direct["delta"]) <= 1e-15
            assert abs(ab["delta_lo"] - direct["delta_lo"]) <= 1e-15
            assert abs(ab["delta_hi"] - direct["delta_hi"]) <= 1e-15

    # decomposition: the parts add up to the MSE
    cols_dec, rows_dec = _read_csv(d1 / "ladder_decomposition.csv")
    assert cols_dec == ldet.DECOMPOSITION_COLUMNS
    assert len(rows_dec) == len(reps)
    for r in rows_dec:
        mse = float(r["mse"])
        b2, sc2, un = float(r["bias2"]), float(r["scale2"]), float(r["unexplained"])
        assert abs(b2 + sc2 + un - mse) <= 1e-12
        assert abs(float(r["bias2_share"]) + float(r["scale2_share"]) + float(r["unexplained_share"]) - 1.0) <= 1e-12
        assert abs(float(r["rest_F_lo"]) - (un - float(r["F_lo"]))) <= 1e-12
        assert abs(float(r["rest_F_hi"]) - (un - float(r["F_hi_per_answer"]))) <= 1e-12
        mp = float(r["mse_mean_predictor"])
        assert abs(float(r["gap_closed_F_lo"]) - (mp - mse) / (mp - float(r["F_lo"]))) <= 1e-12
        assert abs(float(r["gap_closed_F_hi"]) - (mp - mse) / (mp - float(r["F_hi"]))) <= 1e-12

    # a changed number in an earlier table must raise
    fake_res = tmp_path / "fake_res"
    (fake_res / "tables").mkdir(parents=True)
    with open(fake_res / "tables" / "noise_floor_by_model.csv", "w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "split", "set", "F_hi_set", "mse_C", "rmse_C", "mse_mean_predictor",
                "F_lo", "F_hi", "excess_lo", "excess_hi", "gap_closed_F_lo", "gap_closed_F_hi",
            ],
        )
        w.writeheader()
        r0 = rows_dec[0]
        w.writerow(
            {
                "split": "full test split",
                "set": f"{r0['job']}/{r0['stage']}",
                "F_hi_set": r0["F_hi_set"],
                "mse_C": float(r0["mse"]) + 0.01,   # off by more than 1e-9
                "rmse_C": r0["rmse"],
                "mse_mean_predictor": r0["mse_mean_predictor"],
                "F_lo": r0["F_lo"],
                "F_hi": r0["F_hi"],
                "excess_lo": r0["excess_lo"],
                "excess_hi": r0["excess_hi"],
                "gap_closed_F_lo": r0["gap_closed_F_lo"],
                "gap_closed_F_hi": r0["gap_closed_F_hi"],
            }
        )
    with pytest.raises(AssertionError, match="disagrees with earlier analysis tables"):
        ldet._verify_against_earlier_tables(rows_dec, fake_res)

    # question_by_kind: the 10 questions give back the pooled RMSE of each kind
    cols_qbk, rows_qbk = _read_csv(d1 / "ladder_question_by_kind.csv")
    assert cols_qbk == ldet.QUESTION_BY_KIND_COLUMNS
    assert len(rows_qbk) == len(reps) * len(ldet.QUESTION_BY_KIND_CLASSES) * len(ldet.QUESTIONS)
    groups, _ = ld._galaxy_groups(targets, votes)
    kind_masks = {g: m for sb, g, _, m, _ in groups if sb == "first_question_majority"}
    for rep in reps:
        b = bundle[(rep["job"], rep["stage"])]
        for kg in ldet.QUESTION_BY_KIND_CLASSES:
            sub = [
                r for r in rows_qbk
                if (r["rung"], r["kind"], r["validation_set"], r["first_question_majority"])
                == (rep["rung"], rep["kind"], rep["validation_set"], kg)
            ]
            assert [r["question"] for r in sub] == list(ldet.QUESTIONS)
            km = kind_masks[kg]
            exp_cells = int(round(float(b["cells"][km].sum())))
            exp_rmse = math.sqrt(float(b["sq"][km].sum()) / exp_cells)
            assert sum(int(r["n_cells"]) for r in sub) == exp_cells
            rebuilt = math.sqrt(sum(int(r["n_cells"]) * float(r["rmse"]) ** 2 for r in sub) / exp_cells)
            assert abs(rebuilt - exp_rmse) <= 1e-12

    # examples_questions: galaxies and errors as in the examples
    cols_exq, rows_exq = _read_csv(d1 / "ladder_examples_questions.csv")
    assert cols_exq == ldet.EXAMPLES_QUESTIONS_COLUMNS
    assert all("image" not in c and "path" not in c for c in cols_exq)
    assert len(rows_exq) == len(ex_rows) * N_ANSWERS
    for idx_ex, ex in enumerate(ex_rows):
        chunk = rows_exq[idx_ex * N_ANSWERS : (idx_ex + 1) * N_ANSWERS]
        assert [(r["question"], r["answer"]) for r in chunk] == ANSWER_KEYS
        assert all(r["galaxy_id"] == ex["galaxy_id"] for r in chunk)
        scored = [r for r in chunk if r["is_scored"] == "True"]
        assert len(scored) == int(ex["n_scored_cells"])
        assert abs(sum(float(r["sq_error_rep"]) for r in scored) / len(scored) - float(ex["error_rep"])) <= 1e-12
        assert abs(sum(float(r["sq_error_2018"]) for r in scored) / len(scored) - float(ex["error_2018"])) <= 1e-12


def test_real_kind_by_votes_adds_up_to_whole_and_by_galaxy_kind():
    kbv_path = TABLES / "ladder_kind_by_votes.csv"
    bgk_path = TABLES / "ladder_by_galaxy_kind.csv"
    sum_path = TABLES / "ladder_summary.csv"
    if not (kbv_path.exists() and bgk_path.exists() and sum_path.exists()):
        pytest.skip("ladder detail tables not built yet")

    cols, rows = _read_csv(kbv_path)
    assert cols == ldet.KIND_BY_VOTES_COLUMNS
    _, bgk_rows = _read_csv(bgk_path)
    _, sum_rows = _read_csv(sum_path)

    reps = lc.representatives(include_kinds=True)
    full_test_n = len(predictions.ids("test"))

    # kinds and bins as in ladder_by_galaxy_kind.csv
    bgk_kinds = list(dict.fromkeys(r["group"] for r in bgk_rows if r["split_by"] == "first_question_majority"))
    bgk_bins = list(dict.fromkeys(r["group"] for r in bgk_rows if r["split_by"] == "vote_count_bin"))
    assert bgk_kinds == list(QUESTIONS["smooth-or-featured"])
    seen_cells = list(dict.fromkeys((r["first_question_majority"], r["vote_count_bin"]) for r in rows))
    expected_order = [(kg, vg) for kg in bgk_kinds for vg in bgk_bins if (kg, vg) in seen_cells]
    assert seen_cells == expected_order
    assert len(rows) == len(seen_cells) * len(reps)

    expected_keys = [
        (kg, vg, rep["rung"], rep["kind"], rep["validation_set"])
        for kg, vg in seen_cells
        for rep in reps
    ]
    got_keys = [
        (r["first_question_majority"], r["vote_count_bin"], r["rung"], r["kind"], r["validation_set"])
        for r in rows
    ]
    assert got_keys == expected_keys

    bgk_by = {
        (r["rung"], r["kind"], r["validation_set"], r["split_by"], r["group"]): r
        for r in bgk_rows
    }
    sum_by = {(r["rung"], r["kind"], r["representative_validation_set"]): r for r in sum_rows}

    for rep in reps:
        rk = (rep["rung"], rep["kind"], rep["validation_set"])
        sub = [r for r in rows if (r["rung"], r["kind"], r["validation_set"]) == rk]
        tot_g = sum(int(r["n_galaxies"]) for r in sub)
        tot_c = sum(int(r["n_cells"]) for r in sub)
        assert tot_g == full_test_n
        assert tot_c == 457013

        # the cells give back the full-test RMSE
        rebuilt_rmse = math.sqrt(sum(int(r["n_cells"]) * float(r["pooled_mse"]) for r in sub) / tot_c)
        assert abs(rebuilt_rmse - float(sum_by[rk]["representative_test_rmse"])) <= lc.EXACT

        # sums over the vote bins of a kind
        for kg in bgk_kinds:
            ksub = [r for r in sub if r["first_question_majority"] == kg]
            ref_r = bgk_by[(*rk, "first_question_majority", kg)]
            ng = sum(int(r["n_galaxies"]) for r in ksub)
            nc = sum(int(r["n_cells"]) for r in ksub)
            assert ng == int(ref_r["n_galaxies"])
            assert nc == int(ref_r["n_cells"])
            m_err = sum(int(r["n_galaxies"]) * float(r["mean_per_galaxy_error"]) for r in ksub) / ng
            p_mse = sum(int(r["n_cells"]) * float(r["pooled_mse"]) for r in ksub) / nc
            assert abs(m_err - float(ref_r["mean_per_galaxy_error"])) <= lc.EXACT
            assert abs(p_mse - float(ref_r["pooled_mse"])) <= lc.EXACT
            assert abs(math.sqrt(p_mse) - float(ref_r["pooled_rmse"])) <= lc.EXACT

        # sums over the kinds of a vote bin
        for vg in bgk_bins:
            vsub = [r for r in sub if r["vote_count_bin"] == vg]
            ref_r = bgk_by[(*rk, "vote_count_bin", vg)]
            ng = sum(int(r["n_galaxies"]) for r in vsub)
            nc = sum(int(r["n_cells"]) for r in vsub)
            assert ng == int(ref_r["n_galaxies"])
            assert nc == int(ref_r["n_cells"])
            m_err = sum(int(r["n_galaxies"]) * float(r["mean_per_galaxy_error"]) for r in vsub) / ng
            p_mse = sum(int(r["n_cells"]) * float(r["pooled_mse"]) for r in vsub) / nc
            assert abs(m_err - float(ref_r["mean_per_galaxy_error"])) <= lc.EXACT
            assert abs(p_mse - float(ref_r["pooled_mse"])) <= lc.EXACT

        for r in sub:
            assert r["decided_after_test_scores_seen"] == "yes"
            assert r["protocol"] == lc.PROTOCOL
            assert float(r["pooled_rmse_lo"]) <= float(r["pooled_rmse"]) <= float(r["pooled_rmse_hi"])
            if rep["rung"] == "network_2018":
                assert float(r["delta_vs_2018"]) == 0.0
                assert float(r["delta_pooled_rmse_vs_2018"]) == 0.0


def test_real_pairs_verdicts_fairness_and_agreement_with_vs_2018():
    pairs_path = TABLES / "ladder_pairs.csv"
    vs_path = TABLES / "ladder_vs_2018.csv"
    if not (pairs_path.exists() and vs_path.exists()):
        pytest.skip("ladder_pairs.csv or ladder_vs_2018.csv not built yet")

    cols, rows = _read_csv(pairs_path)
    assert cols == ldet.PAIRS_COLUMNS
    _, vs_rows = _read_csv(vs_path)
    vs_all = {(r["job"], r["stage"]): r for r in vs_rows if r["question"] == "all"}

    reps = lc.representatives(include_kinds=True)
    unique, _ = ldet.unique_representatives(reps)
    assert len(unique) == 11
    assert len(rows) == 55

    expected_pairs = [
        (unique[i]["job"], unique[i]["stage"], unique[j]["job"], unique[j]["stage"])
        for i in range(len(unique))
        for j in range(i + 1, len(unique))
    ]
    assert [(r["job_a"], r["stage_a"], r["job_b"], r["stage_b"]) for r in rows] == expected_pairs

    unique_by_key = {(r["job"], r["stage"]): r for r in unique}
    vs_2018_checked = 0
    for r in rows:
        assert r["decided_after_test_scores_seen"] == "yes"
        assert r["protocol"] == lc.PROTOCOL
        assert int(r["n_resamples"]) == lc.N_RESAMPLES
        assert int(r["seed"]) == lc.SEED
        ra, rb = float(r["rmse_a"]), float(r["rmse_b"])
        d, lo, hi = float(r["delta"]), float(r["delta_lo"]), float(r["delta_hi"])
        assert abs(d - (ra - rb)) <= 1e-12
        assert lo <= d <= hi
        assert r["verdict"] == ldet.pair_verdict(lo, hi)
        assert 0.0 <= float(r["share_first_lower"]) <= 1.0
        assert 0.0 <= float(r["share_resamples_below_zero"]) <= 1.0
        assert r["fair_comparison"]

        # same answer in both orders, and never yes for different validation sets
        rep_a = unique_by_key[(r["job_a"], r["stage_a"])]
        rep_b = unique_by_key[(r["job_b"], r["stage_b"])]
        f_ab, _ = ldet.fair_comparison_assessment(rep_a, rep_b)
        f_ba, _ = ldet.fair_comparison_assessment(rep_b, rep_a)
        assert f_ab == f_ba == r["fair_comparison"]
        if r["validation_set_a"] != r["validation_set_b"]:
            assert r["fair_comparison"] != "yes"
            assert "different validation sets" in r["fair_comparison"]

        # pairs with the 2018 network agree with ladder_vs_2018.csv
        if (r["job_a"], r["stage_a"]) == ("baseline", "recomputed_bn_best"):
            vs = vs_all[(r["job_b"], r["stage_b"])]
            vs_2018_checked += 1
            # ladder_pairs has baseline - rep, ladder_vs_2018 has rep - baseline
            assert abs(d + float(vs["delta"])) <= lc.EXACT
            assert abs(lo + float(vs["delta_hi"])) <= lc.EXACT
            assert abs(hi + float(vs["delta_lo"])) <= lc.EXACT
            assert abs(ra - float(vs["ref_rmse"])) <= lc.EXACT
            assert abs(rb - float(vs["rmse"])) <= lc.EXACT
            assert abs((1.0 - float(r["share_first_lower"])) - float(vs["share_galaxies_lower_error"])) <= lc.EXACT
            expected_v = {"better": "second better", "worse": "first better", "not separated": "not separated"}[
                vs["verdict"]
            ]
            assert r["verdict"] == expected_v
    assert vs_2018_checked == len(unique) - 1


def test_real_decomposition_matches_earlier_tables_and_identities():
    dec_path = TABLES / "ladder_decomposition.csv"
    sum_path = TABLES / "ladder_summary.csv"
    if not (dec_path.exists() and sum_path.exists()):
        pytest.skip("ladder_decomposition.csv not built yet")

    cols, rows = _read_csv(dec_path)
    assert cols == ldet.DECOMPOSITION_COLUMNS
    _, srows = _read_csv(sum_path)
    assert len(rows) == len(srows) == 13
    assert [(r["rung"], r["kind"], r["validation_set"], r["job"], r["stage"]) for r in rows] == [
        (s["rung"], s["kind"], s["representative_validation_set"], s["representative_job"], s["representative_stage"])
        for s in srows
    ]

    ldet._verify_against_earlier_tables(rows, REPO / "results")

    for r, s in zip(rows, srows):
        assert r["decided_after_test_scores_seen"] == "yes"
        assert r["protocol"] == lc.PROTOCOL
        assert int(r["n_resamples"]) == lc.N_RESAMPLES
        assert int(r["seed"]) == lc.SEED
        assert abs(float(r["rmse"]) - float(s["representative_test_rmse"])) <= lc.EXACT
        assert abs(float(r["rmse_lo"]) - float(s["representative_test_rmse_lo"])) <= 1e-12
        assert abs(float(r["rmse_hi"]) - float(s["representative_test_rmse_hi"])) <= 1e-12
        mse = float(r["mse"])
        b2, sc2, un = float(r["bias2"]), float(r["scale2"]), float(r["unexplained"])
        assert abs(b2 + sc2 + un - mse) <= lc.EXACT
        assert abs(float(r["bias2_share"]) + float(r["scale2_share"]) + float(r["unexplained_share"]) - 1.0) <= lc.EXACT
        for metric in ("mse", "rmse", "F_lo", "F_hi", "excess_lo", "excess_hi", "gap_closed_F_lo", "gap_closed_F_hi",
                       "bias2", "scale2", "unexplained"):
            assert float(r[f"{metric}_lo"]) <= float(r[metric]) <= float(r[f"{metric}_hi"])


def test_real_question_by_kind_and_examples_questions_invariants():
    qbk_path = TABLES / "ladder_question_by_kind.csv"
    bgk_path = TABLES / "ladder_by_galaxy_kind.csv"
    ex_path = TABLES / "ladder_examples.csv"
    exq_path = TABLES / "ladder_examples_questions.csv"
    if not (qbk_path.exists() and bgk_path.exists() and ex_path.exists() and exq_path.exists()):
        pytest.skip("question-by-kind or examples-questions tables not built yet")

    reps = lc.representatives(include_kinds=True)
    _, bgk_rows = _read_csv(bgk_path)
    bgk_by = {
        (r["rung"], r["kind"], r["validation_set"], r["group"]): r
        for r in bgk_rows
        if r["split_by"] == "first_question_majority"
    }

    cols_q, rows_q = _read_csv(qbk_path)
    assert cols_q == ldet.QUESTION_BY_KIND_COLUMNS
    assert len(rows_q) == len(reps) * len(ldet.QUESTION_BY_KIND_CLASSES) * len(ldet.QUESTIONS)
    expected_q_keys = [
        (rep["rung"], rep["kind"], rep["validation_set"], kg, q)
        for rep in reps
        for kg in ldet.QUESTION_BY_KIND_CLASSES
        for q in ldet.QUESTIONS
    ]
    assert [
        (r["rung"], r["kind"], r["validation_set"], r["first_question_majority"], r["question"])
        for r in rows_q
    ] == expected_q_keys

    for rep in reps:
        rk = (rep["rung"], rep["kind"], rep["validation_set"])
        for kg in ldet.QUESTION_BY_KIND_CLASSES:
            sub = [
                r for r in rows_q
                if (r["rung"], r["kind"], r["validation_set"], r["first_question_majority"]) == (*rk, kg)
            ]
            ref_bgk = bgk_by[(*rk, kg)]
            nc = sum(int(r["n_cells"]) for r in sub)
            assert nc == int(ref_bgk["n_cells"])
            rebuilt = math.sqrt(sum(int(r["n_cells"]) * float(r["rmse"]) ** 2 for r in sub) / nc)
            assert abs(rebuilt - float(ref_bgk["pooled_rmse"])) <= lc.EXACT
            for r in sub:
                assert r["decided_after_test_scores_seen"] == "yes"
                assert r["protocol"] == lc.PROTOCOL
                assert r["verdict"] == lv.verdict(float(r["delta_lo"]), float(r["delta_hi"]))
                assert abs(float(r["delta"]) - (float(r["rmse"]) - float(r["ref_rmse"]))) <= lc.EXACT
                if rep["rung"] == "network_2018":
                    assert float(r["delta"]) == 0.0
                    assert r["verdict"] == "not separated"

    _, ex_rows = _read_csv(ex_path)
    cols_eq, rows_eq = _read_csv(exq_path)
    assert cols_eq == ldet.EXAMPLES_QUESTIONS_COLUMNS
    assert all("image" not in c and "path" not in c for c in cols_eq)
    assert len(rows_eq) == len(ex_rows) * N_ANSWERS
    ex_galaxies = {r["galaxy_id"] for r in ex_rows}
    eq_galaxies = {r["galaxy_id"] for r in rows_eq}
    assert eq_galaxies == ex_galaxies

    for idx_ex, ex in enumerate(ex_rows):
        chunk = rows_eq[idx_ex * N_ANSWERS : (idx_ex + 1) * N_ANSWERS]
        assert [(r["question"], r["answer"]) for r in chunk] == ANSWER_KEYS
        for r in chunk:
            assert (r["rung"], r["kind"], r["validation_set"], r["job"], r["stage"], r["direction"], r["rank"], r["galaxy_id"]) == (
                ex["rung"], ex["kind"], ex["validation_set"], ex["job"], ex["stage"], ex["direction"], ex["rank"], ex["galaxy_id"]
            )
            assert "/" not in r["galaxy_id"]
            assert r["decided_after_test_scores_seen"] == "yes"
            assert r["protocol"] == lc.PROTOCOL
        scored = [r for r in chunk if r["is_scored"] == "True"]
        unscored = [r for r in chunk if r["is_scored"] == "False"]
        assert len(scored) == int(ex["n_scored_cells"])
        assert all(r["vol_fraction"] == "" and r["sq_error_rep"] == "" for r in unscored)
        assert abs(sum(float(r["sq_error_rep"]) for r in scored) / len(scored) - float(ex["error_rep"])) <= lc.EXACT
        assert abs(sum(float(r["sq_error_2018"]) for r in scored) / len(scored) - float(ex["error_2018"])) <= lc.EXACT
        # the first question as in ladder_examples.csv
        q0_map = {r["answer"]: r for r in chunk[:3]}
        for ans, col_suf in (("smooth", "smooth"), ("featured-or-disk", "featured_or_disk"), ("artifact", "artifact")):
            assert abs(float(q0_map[ans]["vol_fraction"]) - float(ex[f"vol_{col_suf}"])) <= 1e-12
            assert abs(float(q0_map[ans]["pred_rep"]) - float(ex[f"pred_rep_{col_suf}"])) <= 1e-12
            assert abs(float(q0_map[ans]["pred_2018"]) - float(ex[f"pred_2018_{col_suf}"])) <= 1e-12


def test_real_throughput_agrees_with_source_records():
    tp_path = TABLES / "ladder_throughput.csv"
    cost_path = TABLES / "ladder_cost.csv"
    if not (tp_path.exists() and cost_path.exists()):
        pytest.skip("ladder_throughput.csv or ladder_cost.csv not built yet")

    cols, rows = _read_csv(tp_path)
    assert cols == ldet.THROUGHPUT_COLUMNS
    _, crows = _read_csv(cost_path)
    cost_by_key = {(c["job"], c["stage"]): c for c in crows}

    members = lc.load_members()
    expected_members = [
        m for m in members
        if not m["is_superseded"]
        and m["test_rmse"] is not None
        and (
            m["rung"] == "agent_networks"
            or (m["rung"] == "fine_tuned" and m["kind"] in ("image_encoder_head", "vlm_head"))
        )
    ]
    assert len(rows) == len(expected_members) == 48
    assert [(r["rung"], r["kind"], r["job"], r["stage"]) for r in rows] == [
        (m["rung"], m["kind"], m["job"], m["stage"]) for m in expected_members
    ]

    for r, m in zip(rows, expected_members):
        job, stage = r["job"], r["stage"]
        assert r["decided_after_test_scores_seen"] == "yes"
        assert r["protocol"] == lc.PROTOCOL
        assert float(r["test_rmse"]) == pytest.approx(float(cost_by_key[(job, stage)]["test_rmse"]), abs=1e-12)
        assert int(r["parameters"]) == m["parameters"]
        assert int(r["images_seen"]) == m["images_seen"]
        assert float(r["run_train_seconds"]) == pytest.approx(float(m["train_seconds"]), abs=1e-12)

        folder = JOBS / job
        info = json.loads((folder / "job.json").read_text())
        later = approaches.later_of(stage, info)
        if later:
            base_stage, which = later
            rec = json.loads((folder / info["later_stages"][base_stage] / "record.json").read_text())
            if which == "kept":
                kept_idx = rec["readings"]["best_on_val_pool"]["reading"]
                kept_r = next(x for x in rec["readings"]["curve"] if x["reading"] == kept_idx)
                assert float(r["train_seconds"]) == pytest.approx(float(kept_r["elapsed"]), abs=1e-12)
                assert int(r["steps"]) == int(kept_r["steps"])
            else:
                assert float(r["train_seconds"]) == pytest.approx(float(rec["train_seconds"]), abs=1e-12)
                assert int(r["steps"]) == int(rec["steps"])
        else:
            sub = "final_second_start" if stage == "f_second_start" else "final"
            rec = json.loads((folder / sub / "record.json").read_text())
            assert float(r["train_seconds"]) == pytest.approx(float(rec["train_seconds"]), abs=1e-12)
            assert int(r["steps"]) == int(rec["steps"])

        # not recorded for the searched networks
        if m["rung"] == "agent_networks":
            assert r["trainable_parameters"] == ""
            assert "trainable_parameters not recorded" in r["note"]
        else:
            assert int(r["trainable_parameters"]) == int(rec["trainable_params"])

        assert float(r["passes_over_gz2_train"]) == pytest.approx(
            int(r["images_seen_gz2"]) / ldet.GZ2_TRAIN_ROWS, abs=1e-12
        )
        assert float(r["passes_over_training_split"]) == pytest.approx(
            int(r["images_seen"]) / int(r["training_split_rows"]), abs=1e-12
        )
        assert float(r["images_per_second"]) == pytest.approx(
            int(r["images_seen"]) / float(r["train_seconds"]), abs=1e-12
        )


def test_real_tables_rebuild_identically_twice(tmp_path):
    labels = lc.load_test_labels()
    if labels is None or not all((TABLES / name).exists() for name in DETAIL_TABLES):
        pytest.skip("GZ2_DIR not set or detail tables not present")

    members = lc.load_members()
    reps = lc.representatives(members, include_kinds=True)
    bundle = ldet.load_representative_detail_bundle(reps, labels)
    _, examples_rows = _read_csv(TABLES / "ladder_examples.csv")
    all_sets = analyses.sets_for("test")
    analyses_lab = analyses.labels("test")

    d1 = tmp_path / "twice_a"
    d2 = tmp_path / "twice_b"
    p1 = ldet.build_tables_from_preloaded(
        reps, members, bundle, labels, examples_rows, all_sets, analyses_lab,
        tables_dir=d1, n_resamples=200, seed=0,
    )
    p2 = ldet.build_tables_from_preloaded(
        reps, members, bundle, labels, examples_rows, all_sets, analyses_lab,
        tables_dir=d2, n_resamples=200, seed=0,
    )
    for a, b in zip(p1, p2):
        assert a.read_bytes() == b.read_bytes(), f"{a.name} differed between two consecutive rebuilds"

    # a rebuild with all 10,000 resamples gives the files in results/tables/
    d_full = tmp_path / "full"
    p_full = ldet.build_tables_from_preloaded(
        reps, members, bundle, labels, examples_rows, all_sets, analyses_lab,
        tables_dir=d_full, n_resamples=lc.N_RESAMPLES, seed=lc.SEED,
    )
    for rebuilt in p_full:
        assert rebuilt.read_bytes() == (TABLES / rebuilt.name).read_bytes(), (
            f"{rebuilt.name} differed from results/tables/{rebuilt.name}"
        )

    # mirrored numbers for one real pair
    unique, groups_by_key = ldet.unique_representatives(reps)
    k0, k1 = (unique[1]["job"], unique[1]["stage"]), (unique[6]["job"], unique[6]["stage"])
    boot = lc.resampled_rmse(
        np.stack([bundle[k0]["sq"], bundle[k1]["sq"]]), bundle[k0]["cells"], n=200, seed=0
    )
    ab = ldet.compare_representative_pair(
        unique[1], unique[6], bundle[k0], bundle[k1], boot[0], boot[1],
        groups_by_key=groups_by_key, n_resamples=200, seed=0,
    )
    ba = ldet.compare_representative_pair(
        unique[6], unique[1], bundle[k1], bundle[k0], boot[1], boot[0],
        groups_by_key=groups_by_key, n_resamples=200, seed=0,
    )
    assert abs(ab["delta"] + ba["delta"]) <= 1e-15
    assert abs(ab["delta_lo"] + ba["delta_hi"]) <= 1e-15
    assert abs(ab["delta_hi"] + ba["delta_lo"]) <= 1e-15
    assert abs(ab["share_first_lower"] + ba["share_first_lower"] - 1.0) <= 1e-15
    assert ab["fair_comparison"] == ba["fair_comparison"]
