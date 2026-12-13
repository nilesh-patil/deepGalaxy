"""Tests of search/ladder_summary.py and of the two tables it writes."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from search import ladder_common as lc
from search import ladder_summary as ls

REPO = Path(__file__).resolve().parent.parent

EXPECTED_SUMMARY_KEYS = [
    ("network_2018", "all", lc.VAL_300),
    ("agent_networks", "all", lc.VAL_300),
    ("agent_networks", "all", lc.VAL_POOL),
    ("vlm_plain_prompt", "all", lc.VAL_300),
    ("vlm_optimised_prompt", "all", lc.VAL_300),
    ("vlm_prompt_program", "all", lc.VAL_300),
    ("fine_tuned", "image_encoder_head", lc.VAL_300),
    ("fine_tuned", "image_encoder_head", lc.VAL_POOL),
    ("fine_tuned", "vlm_head", lc.VAL_300),
    ("fine_tuned", "vlm_adapter_prompt", lc.VAL_300),
    ("fine_tuned", "vlm_text_search", lc.VAL_POOL),
    ("fine_tuned", "all", lc.VAL_300),
    ("fine_tuned", "all", lc.VAL_POOL),
]


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def test_member_table_columns_completeness_and_row_order(tmp_path):
    members_path = REPO / "results" / "tables" / "ladder_members.csv"
    approaches_path = REPO / "results" / "tables" / "approaches.csv"
    if not members_path.exists() or not approaches_path.exists():
        pytest.skip("ladder_members.csv or approaches.csv not present")

    cols, rows = _read_csv(members_path)
    assert cols == ls.MEMBER_COLUMNS

    _, all_approaches = _read_csv(approaches_path)
    excluded = [r for r in all_approaches if r["approach"] in lc.EXCLUDED_APPROACHES]
    assert len(rows) + len(excluded) == len(all_approaches)

    assert len({(r["job"], r["stage"]) for r in rows}) == len(rows)
    assert all(r["decided_after_test_scores_seen"] == "yes" for r in rows)
    assert all(r["protocol"] == lc.PROTOCOL for r in rows)

    rung_positions = [lc.RUNGS.index(r["rung"]) for r in rows]
    assert rung_positions == sorted(rung_positions)

    rebuilt = ls.build_members()
    out = lc.write_csv("ladder_members.csv", ls.MEMBER_COLUMNS, rebuilt, tables_dir=tmp_path)
    assert out.read_bytes() == members_path.read_bytes()


def test_summary_table_columns_row_order_and_invariants():
    summary_path = REPO / "results" / "tables" / "ladder_summary.csv"
    members_path = REPO / "results" / "tables" / "ladder_members.csv"
    if not summary_path.exists() or not members_path.exists():
        pytest.skip("ladder_summary.csv or ladder_members.csv not present")

    cols, rows = _read_csv(summary_path)
    assert cols == ls.SUMMARY_COLUMNS
    assert [(r["rung"], r["kind"], r["representative_validation_set"]) for r in rows] == EXPECTED_SUMMARY_KEYS

    _, mrows = _read_csv(members_path)
    const_vals = {float(r["constant_answer_rmse"]) for r in rows}
    assert len(const_vals) == 1

    for r in rows:
        assert r["decided_after_test_scores_seen"] == "yes"
        assert r["protocol"] == lc.PROTOCOL
        assert int(r["n_resamples"]) == lc.N_RESAMPLES
        assert int(r["seed"]) == lc.SEED

        rung, kind = r["rung"], r["kind"]
        group = [m for m in mrows if m["rung"] == rung and (kind == lc.WHOLE_RUNG or m["kind"] == kind)]
        ranked = [m for m in group if m["is_superseded"] != "True" and m["test_rmse"] != ""]
        assert int(r["n_rows"]) == len(group)
        assert int(r["n_rows_with_test_rmse"]) == len(ranked)
        assert int(r["n_models"]) == len({m["model"] for m in group if m["model"]})
        assert int(r["n_jobs"]) == len({m["job"] for m in group if m["job"]})
        assert int(r["n_collapsed_to_constant"]) == sum(1 for m in group if m["collapsed_to_constant"] == "True")

        rep_rmse = float(r["representative_test_rmse"])
        lo, hi = float(r["representative_test_rmse_lo"]), float(r["representative_test_rmse_hi"])
        best, med, worst = float(r["best_test_rmse"]), float(r["median_test_rmse"]), float(r["worst_test_rmse"])
        assert lo <= rep_rmse <= hi
        assert best <= med <= worst
        assert best <= rep_rmse <= worst

        assert int(r["representative_parameters"]) > 0
        assert float(r["representative_gpu_hours"]) > 0
        assert float(r["rung_gpu_hours"]) >= float(r["representative_gpu_hours"])

    by = {(r["rung"], r["kind"], r["representative_validation_set"]): r for r in rows}
    for rung in ls.PROMPT_ONLY_RUNGS:
        assert int(by[(rung, "all", lc.VAL_300)]["representative_trainable_parameters"]) == 0
    assert "collapsed to a constant" in by[("vlm_prompt_program", "all", lc.VAL_300)]["note"]
    for key in (
        ("agent_networks", "all", lc.VAL_300),
        ("agent_networks", "all", lc.VAL_POOL),
        ("fine_tuned", "image_encoder_head", lc.VAL_300),
        ("fine_tuned", "image_encoder_head", lc.VAL_POOL),
        ("fine_tuned", "all", lc.VAL_300),
        ("fine_tuned", "all", lc.VAL_POOL),
    ):
        assert "2 different validation sets" in by[key]["note"]

    # The whole rung adds up its four kinds. The 8 shared round-1 adapters are in both vlm_head's config search and
    # vlm_adapter_prompt's prerequisites, so their hours are subtracted once.
    kind_hours = sum(
        float(next(r for r in rows if r["rung"] == "fine_tuned" and r["kind"] == k)["rung_gpu_hours"])
        for k in lc.FINE_TUNED_KINDS
    )
    kind_cands = sum(
        int(next(r for r in rows if r["rung"] == "fine_tuned" and r["kind"] == k)["n_candidates"])
        for k in lc.FINE_TUNED_KINDS
    )
    shared_adapter_h = (
        sum(
            float(m["train_seconds"])
            for m in lc.load_members()
            if m["rung"] == "fine_tuned" and m["kind"] == "vlm_adapter_prompt" and m["test_rmse"] is not None
        )
        / 3600.0
    )
    ft_whole = by[("fine_tuned", "all", lc.VAL_300)]
    assert float(ft_whole["rung_gpu_hours"]) == pytest.approx(kind_hours - shared_adapter_h, abs=1e-12)
    assert int(ft_whole["n_candidates"]) == kind_cands
    assert int(by[("fine_tuned", "vlm_head", lc.VAL_300)]["n_candidates"]) == 170
    assert int(by[("fine_tuned", "vlm_adapter_prompt", lc.VAL_300)]["n_candidates"]) == 82
    assert "pre-routing" not in by[("fine_tuned", "vlm_head", lc.VAL_300)]["n_candidates_note"]

    # same numbers as in the cost tables
    cost_path = REPO / "results" / "tables" / "ladder_cost.csv"
    cost_sum_path = REPO / "results" / "tables" / "ladder_cost_summary.csv"
    if cost_path.exists() and cost_sum_path.exists():
        _, crows = _read_csv(cost_path)
        _, csrows = _read_csv(cost_sum_path)
        cost_by_key = {(c["job"], c["stage"]): c for c in crows}
        csum_by_group = {(c["rung"], c["kind"]): c for c in csrows}
        for r in rows:
            c = cost_by_key[(r["representative_job"], r["representative_stage"])]
            cs = csum_by_group[(r["rung"], r["kind"])]
            assert float(r["representative_test_rmse"]) == pytest.approx(float(c["test_rmse"]), abs=1e-12)
            assert float(r["representative_gpu_hours"]) == pytest.approx(
                float(c["run_recorded_gpu_hours"]), abs=1e-12
            )
            assert float(r["rung_gpu_hours"]) == pytest.approx(
                float(cs["rung_total_recorded_gpu_hours"]), abs=1e-12
            )

    # the tolerance depends on whether the stored predictions were rounded
    from search import predictions

    members_by_key = {(m["job"], m["stage"]): m for m in mrows}
    for r in rows:
        m = members_by_key[(r["representative_job"], r["representative_stage"])]
        assert m["is_representative"] == "True"
        assert m["validation_set"] == r["representative_validation_set"]
        assert abs(float(m["val_rmse"]) - float(r["representative_val_rmse"])) <= 1e-12
        kind_file = predictions.source_kind(r["representative_job"], r["representative_stage"], "test")
        tol = lc.EXACT if kind_file == "npy" else lc.ROUNDED
        assert abs(float(r["representative_test_rmse"]) - float(m["test_rmse"])) <= tol


def test_summary_rebuilds_identically_twice_and_matches_stored_csv(tmp_path):
    labels = lc.load_test_labels()
    summary_path = REPO / "results" / "tables" / "ladder_summary.csv"
    if labels is None or not summary_path.exists():
        pytest.skip("GZ2_DIR is not set or ladder_summary.csv not present")

    members = lc.load_members()
    a = ls.build_summary(members, labels=labels, n_resamples=200, seed=lc.SEED)
    b = ls.build_summary(members, labels=labels, n_resamples=200, seed=lc.SEED)
    pa = lc.write_csv("a.csv", ls.SUMMARY_COLUMNS, a, tables_dir=tmp_path)
    pb = lc.write_csv("b.csv", ls.SUMMARY_COLUMNS, b, tables_dir=tmp_path)
    assert pa.read_bytes() == pb.read_bytes()

    # the full rebuild matches the committed table
    full = ls.build_summary(members, labels=labels, n_resamples=lc.N_RESAMPLES, seed=lc.SEED)
    pfull = lc.write_csv("full.csv", ls.SUMMARY_COLUMNS, full, tables_dir=tmp_path)
    assert pfull.read_bytes() == summary_path.read_bytes()

    # the stacked bootstrap gives the same interval as the one for a single row
    first = full[0]
    err = lc.per_galaxy_errors(first["representative_job"], first["representative_stage"], labels=labels)
    single = lc.bootstrap_rmse(err["sq"], err["cells"], n=lc.N_RESAMPLES, seed=lc.SEED)
    assert abs(first["representative_test_rmse"] - single["rmse"]) <= 1e-15
    assert abs(first["representative_test_rmse_lo"] - single["rmse_lo"]) <= 1e-15
    assert abs(first["representative_test_rmse_hi"] - single["rmse_hi"]) <= 1e-15
