"""search/ladder_cost.py: the tables against the job records, the Pareto frontier computed a second time, and identical
rebuilds.
"""

from __future__ import annotations

import ast
import csv
import json
import re
from pathlib import Path

import pytest

from search import ladder_common as lc, ladder_cost

REPO = Path(__file__).resolve().parent.parent
TABLES = REPO / "results" / "tables"
JOBS = REPO / "results" / "jobs"


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _as_float(text: str) -> float | None:
    return None if text in ("", None) else float(text)


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _independent_frontier(
    rows: list[dict],
    cost_col: str,
    anchor_point: tuple[float, float] | None = None,
) -> dict[tuple[str, str], str]:
    pts = [
        (r["job"], r["stage"], _as_float(r[cost_col]), float(r["test_rmse"]))
        for r in rows
    ]
    valid = [(c, e) for (_, _, c, e) in pts if c is not None]
    if anchor_point is not None:
        valid.append(anchor_point)
    out: dict[tuple[str, str], str] = {}
    for j, s, c, e in pts:
        if c is None:
            out[(j, s)] = ""
            continue
        dom = any(oc <= c and oe <= e and (oc < c or oe < e) for (oc, oe) in valid)
        out[(j, s)] = "no" if dom else "yes"
    return out


def test_frontier_on_synthetic_points_including_ties_and_missing():
    rows = [
        {"job": "a", "stage": "s", "cost": 1.0, "test_rmse": 0.30},
        {"job": "a_eq", "stage": "s", "cost": 1.5, "test_rmse": 0.28},     # as good as the anchor
        {"job": "b", "stage": "s", "cost": 2.0, "test_rmse": 0.20},
        {"job": "b_tie", "stage": "s", "cost": 2.0, "test_rmse": 0.20},   # ties with b, so both stay
        {"job": "c", "stage": "s", "cost": 2.0, "test_rmse": 0.25},       # dominated by b
        {"job": "d", "stage": "s", "cost": 3.0, "test_rmse": 0.20},       # dominated by b
        {"job": "e", "stage": "s", "cost": 4.0, "test_rmse": 0.15},
        {"job": "f", "stage": "s", "cost": None, "test_rmse": 0.01},      # no cost, so it dominates nothing
    ]
    got = ladder_cost.compute_frontier(rows, "cost")
    assert got == {
        ("a", "s"): "yes",
        ("a_eq", "s"): "yes",
        ("b", "s"): "yes",
        ("b_tie", "s"): "yes",
        ("c", "s"): "no",
        ("d", "s"): "no",
        ("e", "s"): "yes",
        ("f", "s"): "",
    }
    # the constant answer at zero cost removes every row that is no better than 0.28
    got_const = ladder_cost.compute_frontier(rows, "cost", anchor_point=(0.0, 0.28))
    assert got_const == {
        ("a", "s"): "no",
        ("a_eq", "s"): "no",
        ("b", "s"): "yes",
        ("b_tie", "s"): "yes",
        ("c", "s"): "no",
        ("d", "s"): "no",
        ("e", "s"): "yes",
        ("f", "s"): "",
    }


def test_source_names_no_runs_path_outside_docstrings():
    """The rule of tests/test_results_only.py, checked for this module."""
    path = REPO / "search" / "ladder_cost.py"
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


def test_columns_row_order_and_metadata():
    cost_path = TABLES / "ladder_cost.csv"
    sum_path = TABLES / "ladder_cost_summary.csv"
    if not cost_path.exists() or not sum_path.exists():
        pytest.skip("ladder cost tables not present")

    cols, rows = _read_csv(cost_path)
    scols, srows = _read_csv(sum_path)
    assert cols == ladder_cost.COLUMNS
    assert scols == ladder_cost.SUMMARY_COLUMNS

    expected_members = [m for m in lc.load_members() if m["test_rmse"] is not None]
    assert len(rows) == len(expected_members)
    assert [(r["rung"], r["kind"], r["job"], r["stage"]) for r in rows] == [
        (m["rung"], m["kind"], m["job"], m["stage"]) for m in expected_members
    ]

    for r, m in zip(rows, expected_members):
        assert r["model"] == m["model"]
        assert r["variant"] == m["variant"]
        assert r["validation_set"] == m["validation_set"]
        assert r["is_rung_representative"] == ("yes" if m["is_rung_representative"] else "no")
        assert r["is_kind_representative"] == ("yes" if m["is_kind_representative"] else "no")
        assert r["decided_after_test_scores_seen"] == lc.DECIDED_AFTER
        assert r["protocol"] == lc.PROTOCOL

    expected_groups = []
    for rung in lc.RUNGS:
        if rung == "fine_tuned":
            for kind in lc.FINE_TUNED_KINDS:
                expected_groups.append((rung, kind))
        expected_groups.append((rung, lc.WHOLE_RUNG))
    assert [(s["rung"], s["kind"]) for s in srows] == expected_groups
    for s in srows:
        assert s["decided_after_test_scores_seen"] == lc.DECIDED_AFTER
        assert s["protocol"] == lc.PROTOCOL


def test_costs_agree_with_source_records_and_no_unrecorded_cost_filled():
    cost_path = TABLES / "ladder_cost.csv"
    if not cost_path.exists():
        pytest.skip("ladder_cost.csv not present")
    _, rows = _read_csv(cost_path)
    members_by_key = {(m["job"], m["stage"]): m for m in lc.load_members()}

    n_run_vm = 0
    n_tot_vm = 0
    for r in rows:
        job, stage, rung, kind = r["job"], r["stage"], r["rung"], r["kind"]
        m = members_by_key[(job, stage)]
        folder = JOBS / job
        info = _read_json(folder / "job.json") or {}
        nums = info.get("numbers") or {}
        gt = _read_json(folder / "gpu_time.json") or {}
        vm_rec = gt.get("vm_hours")
        later_rec = gt.get("later_runs") or {}
        st = _read_json(folder / "stage_time.json") or {}

        run_rec = _as_float(r["run_recorded_gpu_hours"])
        tot_rec = _as_float(r["total_recorded_gpu_hours"])
        run_vm = _as_float(r["run_vm_hours"])
        tot_vm = _as_float(r["total_vm_hours"])

        if run_vm is not None:
            n_run_vm += 1
        if tot_vm is not None:
            n_tot_vm += 1

        # expected costs, straight from the job records
        exp_run_rec = exp_tot_rec = exp_run_vm = exp_tot_vm = None
        clean_vm = bool(vm_rec) and not (vm_rec.get("also_ran_on_vms_of") or []) and not (vm_rec.get("its_vms_also_ran") or [])

        if rung == "network_2018":
            exp_run_rec = float(nums["train_seconds"]) / 3600.0
            exp_tot_rec = exp_run_rec
            assert clean_vm
            exp_run_vm = float(vm_rec["total_hours"])
            exp_tot_vm = exp_run_vm
            assert "shared" in r["recorded_gpu_hours_note"] and "shared" in r["vm_hours_note"]

        elif rung == "agent_networks":
            c_s = sum(float(c["train_seconds"]) for c in _read_jsonl(folder / "candidates.jsonl") if c.get("train_seconds") is not None)
            tr_s = float(m["train_seconds"])
            exp_run_rec = tr_s / 3600.0
            if stage == "f":
                exp_tot_rec = (c_s + tr_s) / 3600.0
            elif job.endswith("-repeat"):
                exp_tot_rec = (c_s + tr_s) / 3600.0
                assert clean_vm
                exp_tot_vm = float(vm_rec["total_hours"])
            elif job.endswith("-dspy"):
                prec = _read_json(folder / "proposer" / "record.json")
                ff = _read_json(folder / "bestval_failed_flat" / "record.json")
                ff_s = float(ff["train_seconds"]) if ff else 0.0
                exp_tot_rec = float(prec["gpu_hours_of_those_runs"]) + (c_s + ff_s + tr_s) / 3600.0
                ledger = _read_json(folder / "proposer" / "trial_vm_uptime_ledger.json")
                if clean_vm and ledger:
                    exp_tot_vm = float(vm_rec["total_hours"]) + float(ledger["hours"])
            else:
                exp_tot_rec = (c_s + tr_s) / 3600.0
                base = stage.rsplit("_", 1)[0]
                step = later_rec[base]
                exp_run_vm = (float(step["training_seconds"]) + float(step["scoring_seconds"])) / 3600.0
                assert round(exp_run_vm, 3) == m["gpu_hours"] or stage.endswith("_last")

        elif rung == "vlm_plain_prompt":
            pred_s = float(_read_json(folder / "records" / "test_o_full.json")["predict"]["seconds"])
            exp_run_rec = pred_s / 3600.0
            exp_tot_rec = exp_run_rec

        elif rung == "vlm_optimised_prompt":
            pred_s = float(_read_json(folder / "records" / "test_d_full.json")["predict"]["seconds"])
            done = [a for a in st["prompt_optimisation"]["d"] if a.get("finished")]
            exp_run_rec = pred_s / 3600.0
            exp_tot_rec = (float(done[-1]["seconds_first_to_last_log_line"]) + pred_s) / 3600.0

        elif rung == "vlm_prompt_program":
            sec_d = _read_json(folder / "records" / "test_p_full.json")["seconds"]
            sc_s = float(sec_d.get("score_summed_over_parts") or sec_d["score"])
            c_s = sum(float(c["eval_seconds"]) for c in _read_jsonl(folder / "program_search" / "candidates.jsonl"))
            exp_run_rec = sc_s / 3600.0
            exp_tot_rec = (c_s + sc_s) / 3600.0
            ftc = _read_json(folder / "program_search" / "scored_test" / "full_test_cost.json")
            if ftc:
                exp_run_vm = float(ftc["total_vm_hours_both_starts"])

        elif rung == "fine_tuned" and kind == "image_encoder_head":
            c_s = sum(float(c["train_seconds"]) for c in _read_jsonl(folder / "candidates.jsonl") if c.get("train_seconds") is not None)
            probe_s = float(nums["linear_probe_train_seconds"])
            tr_s = float(m["train_seconds"])
            if stage == "f":
                pred_s = float(_read_json(folder / "records" / "test_f_full.json")["predict"]["seconds"])
                exp_run_rec = (tr_s + pred_s) / 3600.0
                exp_tot_rec = (probe_s + c_s + tr_s + pred_s) / 3600.0
            else:
                exp_run_rec = tr_s / 3600.0
                exp_tot_rec = (probe_s + c_s + tr_s) / 3600.0
                base = stage.rsplit("_", 1)[0]
                step = later_rec[base]
                exp_run_vm = (float(step["training_seconds"]) + float(step["scoring_seconds"])) / 3600.0

        elif rung == "fine_tuned" and kind == "vlm_head":
            c_s = sum(float(c["train_seconds"]) for c in _read_jsonl(folder / "candidates.jsonl") if c.get("train_seconds") is not None)
            tr_s = float(m["train_seconds"])
            pred_s = float(_read_json(folder / "records" / f"test_{stage}_full.json")["predict"]["seconds"])
            exp_run_rec = (tr_s + pred_s) / 3600.0
            if stage == "f_second_start":
                f1_s = float(nums["f_train_seconds"]) + float(_read_json(folder / "records" / "test_f_full.json")["predict"]["seconds"])
                exp_tot_rec = (c_s + f1_s + tr_s + pred_s) / 3600.0
            else:
                exp_tot_rec = (c_s + tr_s + pred_s) / 3600.0

        elif rung == "fine_tuned" and kind == "vlm_adapter_prompt":
            pred_s = float(_read_json(folder / "records" / "test_b_full.json")["predict"]["seconds"])
            done = [a for a in st["prompt_optimisation"]["b"] if a.get("finished")]
            read_s = float(st["text_route_reading"]["seconds"])
            exp_run_rec = pred_s / 3600.0
            exp_tot_rec = (float(m["train_seconds"]) + read_s + float(done[-1]["seconds_first_to_last_log_line"]) + pred_s) / 3600.0

        elif rung == "fine_tuned" and kind == "vlm_text_search":
            fc = _read_json(folder / "text_search" / "final_cost.json")
            step_s = 0.0
            for s in fc["steps"]:
                sec = s.get("seconds")
                if (s.get("parts") or 0) > 1:
                    sp = folder / "text_search" / "final" / s["step"].removeprefix("final scoring ") / "split_parts.json"
                    pts = _read_json(sp)["parts"]
                    sec = sum(float(p["score_seconds"]) for p in pts)
                if sec is not None:
                    step_s += float(sec)
            c_s = sum(float(c["eval_seconds"]) for c in _read_jsonl(folder / "text_search" / "candidates.jsonl"))
            exp_run_rec = step_s / 3600.0
            exp_tot_rec = (c_s + step_s) / 3600.0
            exp_run_vm = float(fc["vm_uptime_gpu_hours"])

        # a missing record must give an empty cell
        for got, exp, label in (
            (run_rec, exp_run_rec, "run_recorded_gpu_hours"),
            (tot_rec, exp_tot_rec, "total_recorded_gpu_hours"),
            (run_vm, exp_run_vm, "run_vm_hours"),
            (tot_vm, exp_tot_vm, "total_vm_hours"),
        ):
            if exp is None:
                assert got is None, f"{job}/{stage} {label}: expected empty, got {got}"
            else:
                assert got == pytest.approx(exp, abs=1e-12, rel=1e-12), f"{job}/{stage} {label}"

        if run_vm is None or tot_vm is None:
            assert r["vm_hours_note"], f"{job}/{stage}: missing vm_hours_note"
        if stage.endswith("_last"):
            assert "shared" in r["recorded_gpu_hours_note"] and "shared" in r["vm_hours_note"]

        rmse = float(r["test_rmse"])
        const_rmse = float(r["constant_answer_rmse"])
        ref_2018 = float(r["network_2018_rep_rmse"])
        imp_c = float(r["improvement_over_constant"])
        imp_18 = float(r["improvement_over_2018"])
        assert imp_c == pytest.approx(const_rmse - rmse, abs=1e-12)
        assert imp_18 == pytest.approx(ref_2018 - rmse, abs=1e-12)
        if job == "baseline" and stage == "recomputed_bn_best":
            assert imp_18 == 0.0

        for col in ladder_cost.COST_COLUMNS:
            short = ladder_cost.COST_SHORT[col]
            cval = _as_float(r[col])
            rc = _as_float(r[f"improvement_over_constant_per_{short}"])
            r18 = _as_float(r[f"improvement_over_2018_per_{short}"])
            if cval is None:
                assert rc is None and r18 is None
            else:
                assert rc == pytest.approx(imp_c / cval, abs=1e-12, rel=1e-12)
                assert r18 == pytest.approx(imp_18 / cval, abs=1e-12, rel=1e-12)

    # rows with VM hours in the published tables
    assert n_run_vm == 39
    assert n_tot_vm == 9


def test_frontier_recomputed_independently_and_summary_consistent():
    cost_path = TABLES / "ladder_cost.csv"
    sum_path = TABLES / "ladder_cost_summary.csv"
    if not cost_path.exists() or not sum_path.exists():
        pytest.skip("ladder cost tables not present")
    _, rows = _read_csv(cost_path)
    _, srows = _read_csv(sum_path)

    ref_2018 = float(rows[0]["network_2018_rep_rmse"])
    assert all(float(r["network_2018_rep_rmse"]) == ref_2018 for r in rows)
    const_rmse = float(rows[0]["constant_answer_rmse"])
    assert all(float(r["constant_answer_rmse"]) == const_rmse for r in rows)

    for col in ladder_cost.COST_COLUMNS:
        expected = _independent_frontier(rows, col)
        expected_const = _independent_frontier(rows, col, anchor_point=(0.0, const_rmse))
        for r in rows:
            k = (r["job"], r["stage"])
            assert r[f"on_frontier_{col}"] == expected[k], f"{r['job']}/{r['stage']} {col}"
            assert r[f"on_frontier_with_constant_{col}"] == expected_const[k], (
                f"{r['job']}/{r['stage']} {col} (with constant)"
            )
            # rows that are no better than the constant answer
            if r[f"on_frontier_with_constant_{col}"] == "yes":
                assert float(r["test_rmse"]) < const_rmse
                assert r[f"on_frontier_{col}"] == "yes"
            if float(r["test_rmse"]) >= const_rmse and _as_float(r[col]) is not None and float(r[col]) > 0.0:
                assert r[f"on_frontier_with_constant_{col}"] == "no"

    by_group = {(s["rung"], s["kind"]): s for s in srows}
    for s in srows:
        rung, kind = s["rung"], s["kind"]
        sub = [r for r in rows if r["rung"] == rung and (kind == lc.WHOLE_RUNG or r["kind"] == kind)]
        beaters = [r for r in sub if float(r["test_rmse"]) < ref_2018]
        assert int(s["n_full_test_rows"]) == len(sub)
        assert int(s["n_beats_2018"]) == len(beaters)

        any_missing = False
        for col in ladder_cost.COST_COLUMNS:
            cb = [r for r in beaters if _as_float(r[col]) is not None]
            if cb:
                best = min(
                    cb,
                    key=lambda r: (
                        float(r[col]),
                        float(r["test_rmse"]),
                        r["stage"].endswith("_last"),
                        r["job"],
                        r["stage"],
                    ),
                )
                assert s[f"cheapest_beating_2018_{col}_row"] == f"{best['job']}/{best['stage']}"
                assert float(s[f"cheapest_beating_2018_{col}"]) == pytest.approx(float(best[col]), abs=1e-12)
                assert float(s[f"cheapest_beating_2018_{col}_rmse"]) == pytest.approx(float(best["test_rmse"]), abs=1e-12)
            else:
                any_missing = True
                assert s[f"cheapest_beating_2018_{col}_row"] == ""
                assert s[f"cheapest_beating_2018_{col}"] == ""
                assert s[f"cheapest_beating_2018_{col}_rmse"] == ""

            frows = sorted(
                (r for r in sub if r[f"on_frontier_{col}"] == "yes"),
                key=lambda r: (float(r[col]), float(r["test_rmse"]), r["job"], r["stage"]),
            )
            assert s[f"frontier_rows_{col}"] == "; ".join(f"{r['job']}/{r['stage']}" for r in frows)

            frows_const = sorted(
                (r for r in sub if r[f"on_frontier_with_constant_{col}"] == "yes"),
                key=lambda r: (float(r[col]), float(r["test_rmse"]), r["job"], r["stage"]),
            )
            assert s[f"frontier_rows_with_constant_{col}"] == "; ".join(
                f"{r['job']}/{r['stage']}" for r in frows_const
            )

        if any_missing:
            assert s["cheapest_beating_2018_note"]

        # the only rung whose VM hours are complete
        if rung == "network_2018":
            assert float(s["rung_total_vm_hours"]) == pytest.approx(12.461, abs=1e-12)
            assert float(s["rung_total_recorded_gpu_hours"]) == pytest.approx(24000.2 / 3600.0, abs=1e-12)
        else:
            assert s["rung_total_vm_hours"] == ""
            assert s["rung_total_vm_hours_note"]

    # the 8 round-1 adapters belong to two kinds and count once
    ft_kinds_sum = sum(float(by_group[("fine_tuned", k)]["rung_total_recorded_gpu_hours"]) for k in lc.FINE_TUNED_KINDS)
    ft_all = float(by_group[("fine_tuned", lc.WHOLE_RUNG)]["rung_total_recorded_gpu_hours"])
    shared_s = sum(
        float(m["train_seconds"])
        for m in lc.load_members()
        if m["rung"] == "fine_tuned" and m["kind"] == "vlm_adapter_prompt" and m["test_rmse"] is not None
    )
    assert ft_all == pytest.approx(ft_kinds_sum - shared_s / 3600.0, abs=1e-12)


def test_tables_rebuild_identically_twice(tmp_path):
    labels = lc.load_test_labels()
    if labels is None:
        pytest.skip("GZ2_DIR is not set")

    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    rows_a, sum_a = ladder_cost.build(labels=labels)
    rows_b, sum_b = ladder_cost.build(labels=labels)
    lc.write_csv("ladder_cost.csv", ladder_cost.COLUMNS, rows_a, tables_dir=dir_a)
    lc.write_csv("ladder_cost_summary.csv", ladder_cost.SUMMARY_COLUMNS, sum_a, tables_dir=dir_a)
    lc.write_csv("ladder_cost.csv", ladder_cost.COLUMNS, rows_b, tables_dir=dir_b)
    lc.write_csv("ladder_cost_summary.csv", ladder_cost.SUMMARY_COLUMNS, sum_b, tables_dir=dir_b)

    for name in ("ladder_cost.csv", "ladder_cost_summary.csv"):
        bytes_a = (dir_a / name).read_bytes()
        bytes_b = (dir_b / name).read_bytes()
        assert bytes_a == bytes_b, f"{name} differed between two consecutive rebuilds"
        if (TABLES / name).exists():
            assert bytes_a == (TABLES / name).read_bytes(), f"{name} differed from results/tables/{name}"
