"""Marks on a search's winner and the rows around it (search/program_tables.py): collapsed winners, the given program
again, reopened searches and the passes of a final."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from search import program_tables  # noqa: E402


def search(results: Path, job: str, candidates: list[dict], winner_round: int, check: dict | None = None) -> None:
    """Write a made-up search. A candidate has round, rmse, collapsed, share, program and given."""
    folder = results / "jobs" / job / "program_search"
    folder.mkdir(parents=True)
    lines = []
    for c in candidates:
        lines.append(json.dumps({"round": c["round"], "candidate": f"c{c['round']:02d}", "given_file": c.get("given", False),
                                 "state": c.get("state", "done"), "val_n": 300, "val_rmse": c.get("rmse"),
                                 "val_constant_rmse": 0.3, "val_collapsed": c.get("collapsed"),
                                 "seconds": {"score": 300.0}, "model_calls": {"score": 600}}))
        if c.get("state", "done") == "done":
            run = folder / f"round_{c['round']:02d}" / "run"
            run.mkdir(parents=True)
            (run / "program.json").write_text(json.dumps({"predict": {"instructions": c["program"]}, "metadata": {"v": c["round"]}}))
            (run / "record.json").write_text(json.dumps({"val_checks": {"share_identical": c.get("share", 0.1)}}))
    (folder / "candidates.jsonl").write_text("\n".join(lines) + "\n")
    (folder / "summary.json").write_text(json.dumps({"model": "m", "winner_round": winner_round}))
    if check is not None:
        (folder / "winner_check.json").write_text(json.dumps(check))


def winners(results: Path) -> dict:
    program_tables.build(results)
    return {r["job"]: r for r in csv.DictReader(open(results / "tables" / "program_search_winners.csv"))}


def test_a_constant_winner_is_marked_and_the_best_other_candidate_stands_beside_it(tmp_path):
    search(tmp_path, "a", [{"round": 1, "rmse": 0.34, "collapsed": True, "program": "given", "given": True},
                           {"round": 2, "rmse": 0.31, "collapsed": True, "share": 1.0, "program": "x"},
                           {"round": 3, "rmse": 0.32, "collapsed": False, "program": "y"},
                           {"round": 4, "rmse": 0.33, "collapsed": False, "program": "z"},
                           {"round": 5, "state": "failed"}], 2, {"passed": True, "candidate": "c02"})
    row = winners(tmp_path)["a"]
    assert row["winner_round"] == "2" and row["winner_mark"] == "collapsed to a constant: one answer for every galaxy"
    assert (row["best_not_collapsed_round"], row["best_not_collapsed_val_rmse"]) == ("3", "0.32")
    assert "not a replacement" in row["best_not_collapsed_note"] and row["winner_check"] == "passed"
    assert (row["candidates"], row["scored"], row["failed"], row["winner_model_calls_per_galaxy"]) == ("5", "4", "1", "2.0")
    table = list(csv.DictReader(open(tmp_path / "tables" / "program_search.csv")))
    assert [r["winner"] for r in table] == ["false", "true", "false", "false", "false"]   # not replaced
    assert [r["winner_mark"] != "" for r in table] == [False, True, False, False, False]


def test_a_winner_within_the_margin_but_not_literally_constant_says_which_mark(tmp_path):
    search(tmp_path, "a", [{"round": 1, "rmse": 0.31, "collapsed": True, "share": 0.2, "program": "given", "given": True}], 1)
    row = winners(tmp_path)["a"]
    assert row["winner_mark"].startswith("collapsed to a constant by the protocol's mark") and row["winner_check"] == "not read yet"
    assert row["best_not_collapsed_round"] == "" and "no other" in row["best_not_collapsed_note"]


def test_the_given_program_again_is_marked_from_the_reading_and_its_copies_are_not_put_beside_it(tmp_path):
    search(tmp_path, "a", [{"round": 1, "rmse": 0.30, "collapsed": False, "program": "given", "given": True},
                           {"round": 2, "rmse": 0.29, "collapsed": False, "program": "given"},
                           {"round": 3, "rmse": 0.29, "collapsed": False, "program": "given"},
                           {"round": 4, "rmse": 0.31, "collapsed": False, "program": "other"}], 2,
           {"passed": True, "candidate": "c02", "identical_to_given": True})
    row = winners(tmp_path)["a"]
    assert row["winner_mark"] == "identical to the given program" and row["winner_program_same_as_given"] == "true"
    assert row["best_not_collapsed_round"] == "4" and row["best_not_collapsed_is_given"] == "false"


def test_an_unmarked_winner_has_nothing_beside_it_and_a_reading_of_another_file_does_not_count(tmp_path):
    search(tmp_path, "a", [{"round": 1, "rmse": 0.30, "collapsed": False, "program": "given", "given": True},
                           {"round": 2, "rmse": 0.29, "collapsed": False, "program": "x"}], 2,
           {"passed": True, "candidate": "c01", "identical_to_given": True})
    row = winners(tmp_path)["a"]
    assert row["winner_mark"] == "" and row["best_not_collapsed_round"] == "" and row["best_not_collapsed_note"] == ""
    assert row["winner_check"] == "not read yet" and row["winner_program_same_as_given"] == "false"


def test_a_run_beside_the_search_is_a_marked_row_and_no_candidate(tmp_path):
    folder = tmp_path / "jobs" / "a" / "text_search"
    folder.mkdir(parents=True)
    rows = [{"round": 1, "candidate": "c01", "given_file": "given.py", "state": "failed", "failure": "harness",
             "failure_note": "failed, harness: files not fetched"},
            {"round": 2, "candidate": "c02", "state": "done", "val_n": 300, "val_rmse": 0.26, "val_constant_rmse": 0.3,
             "val_collapsed": False, "seconds": {"score": 300.0}, "model_calls": {"score": 300}}]
    (folder / "candidates.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (folder / "summary.json").write_text(json.dumps({"model": "m", "winner_round": 2}))
    (folder / "given_again").mkdir()
    (folder / "given_again" / "result.json").write_text(json.dumps({
        "information": "information only, outside the 20, not eligible to win", "candidate": "c01", "val_n": 300,
        "state": "failed", "failure": "out of GPU memory in training", "val_rmse": None, "config": {"batch_size": 4}}))
    row = winners(tmp_path)["a"]
    assert (row["candidates"], row["scored"], row["failed"], row["winner_round"]) == ("2", "1", "1", "2")
    table = list(csv.DictReader(open(tmp_path / "tables" / "program_search.csv")))
    assert [r["round"] for r in table] == ["1", "2", ""] and table[0]["failure_note"].startswith("failed, harness")
    extra = table[2]
    assert extra["outside_the_search"].startswith("information only") and extra["winner"] == "false"
    assert (extra["state"], extra["failure"], extra["given"]) == ("failed", "out of GPU memory in training", "true")
    assert [r["outside_the_search"] for r in table[:2]] == ["", ""]


def test_rounds_lost_to_the_reader_are_shown_as_logged_and_the_late_rounds_are_the_candidates(tmp_path):
    search(tmp_path, "a", [{"round": 1, "rmse": 0.30, "collapsed": False, "program": "given", "given": True},
                           {"round": 2, "rmse": 0.28, "collapsed": False, "program": "x"}], 2)
    folder = tmp_path / "jobs" / "a" / "program_search"
    lines = folder.joinpath("candidates.jsonl").read_text().splitlines()
    late = json.loads(lines[1]) | {"ran_late": "the reader had dropped this generation's files", "read_by": "second reading"}
    folder.joinpath("candidates.jsonl").write_text(lines[0] + "\n" + json.dumps(late) + "\n")
    folder.joinpath("rounds_lost_to_reader.jsonl").write_text(json.dumps(
        {"round": 2, "generation": 1, "slot": 2, "state": "failed", "failure": "no file from the proposer",
         "failure_note": "failed, no file read"}) + "\n")
    summary = json.loads(folder.joinpath("summary.json").read_text()) if folder.joinpath("summary.json").exists() else {}
    folder.joinpath("summary.json").write_text(json.dumps(summary | {
        "reopened": True, "winner_changed": True, "rounds_ran_late": [2],
        "winner_before_reopening": {"round": 1, "candidate": "given", "val_rmse": 0.30}}))
    row = winners(tmp_path)["a"]
    assert (row["candidates"], row["scored"], row["failed"], row["winner_round"]) == ("2", "2", "0", "2")
    assert (row["search_reopened"], row["rounds_ran_late"], row["winner_changed_by_late_rounds"]) == ("true", "2", "true")
    assert (row["winner_before_reopening_round"], row["winner_before_reopening_val_rmse"]) == ("1", "0.3")
    assert "ran late" in row["reopened_note"]
    table = list(csv.DictReader(open(tmp_path / "tables" / "program_search.csv")))
    assert [(r["round"], r["outside_the_search"] != "") for r in table] == [("1", False), ("2", False), ("2", True)]
    assert table[1]["ran_late"].startswith("the reader") and table[1]["read_by"] == "second reading" and table[1]["winner"] == "true"
    assert table[2]["failure"] == "no file from the proposer" and table[2]["winner"] == "false" and "not a candidate" in table[2]["outside_the_search"]


def text_search_after(results: Path, job: str, readings: list[tuple], kept: int, final_program: str, skipped: bool,
                      runs: dict | None = None) -> Path:
    """Write a made-up variant B search with 2-hour run, GEPA and final plan. Readings are (k, rmse, constant)."""
    folder = results / "jobs" / job / "text_search"
    (folder / "two_hour").mkdir(parents=True)
    (folder / "gepa").mkdir()
    (folder / "final").mkdir()
    (folder / "candidates.jsonl").write_text(json.dumps({"round": 1, "candidate": "c01", "given_file": True,
                                                         "state": "done", "val_n": 300, "val_rmse": 0.25}) + "\n")
    (folder / "summary.json").write_text(json.dumps({"model": "m", "winner_round": 1}))
    scored = [{"reading": k, "state": "done", "n": 300, "rmse": r, "constant_rmse": c,
               "collapsed": abs(r - c) <= 0.002} for k, r, c in readings]
    (folder / "two_hour" / "result.json").write_text(json.dumps({"readings_scored": scored, "kept_reading": kept}))
    (folder / "gepa" / "result.json").write_text(json.dumps({"before_rmse_second_300": 0.2, "after_rmse_second_300": 0.2,
                                                             "final_program": final_program}))
    other = "before GEPA" if final_program == "after GEPA" else "after GEPA"
    plan = {"final_program": final_program, "other_program": other,
            "runs": [{"program": final_program, "split": s, "n": n} for s, n in (("val", 2000), ("test_subset", 2000), ("test", 18797))]
            + ([] if skipped else [{"program": other, "split": "val", "n": 2000}]),
            "skipped_runs": [{"program": other, "split": "val", "state": "same program as the final"}] if skipped else []}
    (folder / "final" / "expected_gpu_hours.json").write_text(json.dumps(plan))
    if runs is not None:
        (folder / "final" / "result.json").write_text(json.dumps({"expected": plan, "runs": runs}))
    return folder


def test_a_collapsed_kept_reading_is_marked_with_the_best_other_reading_beside_it(tmp_path):
    text_search_after(tmp_path, "j", [(1, 0.30, 0.25), (2, 0.2794, 0.2804), (3, 0.2800, 0.2805)], kept=2,
                      final_program="after GEPA", skipped=False)
    program_tables.build(tmp_path)
    row = next(r for r in csv.DictReader(open(tmp_path / "tables" / "program_search_winners.csv")) if r["variant"] == "B")
    assert row["kept_reading"] == "2" and row["kept_reading_collapsed"] == "true"
    assert row["best_not_collapsed_reading"] == "1" and row["kept_reading_note"] == program_tables.KEPT_COLLAPSED_NOTE
    steps = [r for r in csv.DictReader(open(tmp_path / "tables" / "text_search_final.csv"))]
    assert [r["step"] for r in steps][:3] == ["2-hour run: reading 1", "2-hour run: reading 2", "2-hour run: reading 3"]
    assert next(r for r in steps if r["step"] == "2-hour run: reading 2")["kept"] == "true"


def test_a_skipped_duplicate_pass_of_the_final_is_a_row_marked_skipped(tmp_path):
    runs = {"final_val": {"state": "done", "rmse": 0.2, "n": 2000}, "final_test_subset": {"state": "done", "rmse": 0.21, "n": 2000}}
    text_search_after(tmp_path, "j", [(1, 0.2, 0.28)], kept=1, final_program="after GEPA", skipped=True, runs=runs)
    program_tables.build(tmp_path)
    steps = {r["step"]: r for r in csv.DictReader(open(tmp_path / "tables" / "text_search_final.csv"))}
    assert steps["final: other_val"]["state"] == "skipped" and steps["final: other_val"]["note"] == program_tables.SKIPPED_NOTE
    assert steps["final: final_val"]["state"] == "done" and steps["final: final_test"]["state"] == "not done yet"
    row = next(r for r in csv.DictReader(open(tmp_path / "tables" / "program_search_winners.csv")) if r["variant"] == "B")
    assert row["final_passes"] == "final_val done; final_test_subset done; final_test not done yet; other_val skipped"
    assert row["kept_reading_note"] == ""                        # not collapsed, so no mark


def test_the_winner_a_reopened_search_replaced_keeps_its_row_marked_superseded(tmp_path):
    search(tmp_path, "j", [{"round": 1, "rmse": 0.30, "program": "a", "given": True},
                           {"round": 2, "rmse": 0.28, "program": "b"}, {"round": 3, "rmse": 0.27, "program": "c"}], 3)
    summary = tmp_path / "jobs" / "j" / "program_search" / "summary.json"
    summary.write_text(json.dumps({"model": "m", "winner_round": 3, "reopened": True, "rounds_ran_late": [3],
                                   "winner_before_reopening": {"round": 2, "candidate": "c02", "val_rmse": 0.28}}))
    program_tables.build(tmp_path)
    rows = {r["round"]: r for r in csv.DictReader(open(tmp_path / "tables" / "program_search.csv"))}
    assert rows["2"]["note"] == program_tables.SUPERSEDED_NOTE and rows["2"]["winner"] == "false"
    assert rows["3"]["winner"] == "true" and rows["3"]["note"] == "" and rows["1"]["note"] == ""


def test_the_other_program_scored_although_it_is_the_same_program_says_so(tmp_path):
    runs = {k: {"state": "done", "rmse": 0.2, "n": 2000} for k in ("final_val", "final_test_subset", "final_test", "other_val")}
    folder = text_search_after(tmp_path, "j", [(1, 0.2, 0.28)], kept=1, final_program="before GEPA", skipped=False, runs=runs)
    gepa = json.loads((folder / "gepa" / "result.json").read_text())
    (folder / "gepa" / "result.json").write_text(json.dumps(dict(gepa, no_instruction_changed=True)))
    for d in ("winner", "gepa"):
        (folder / d).mkdir(exist_ok=True)
        (folder / d / "candidate.py").write_text("x = 1\n")
        (folder / d / "program.json").write_text("{}")
    program_tables.build(tmp_path)
    steps = {r["step"]: r for r in csv.DictReader(open(tmp_path / "tables" / "text_search_final.csv"))}
    assert steps["final: other_val"]["state"] == "done" and steps["final: other_val"]["note"].startswith(program_tables.SAME_TWICE_NOTE)
    assert "GEPA changed no instruction" in steps["GEPA: after"]["note"]
    row = next(r for r in csv.DictReader(open(tmp_path / "tables" / "program_search_winners.csv")) if r["variant"] == "B")
    assert row["final_passes"].endswith("other_val done (the same program as the final, scored twice)")
    (folder / "gepa" / "program.json").write_text('{"changed": 1}')   # the files now differ
    program_tables.build(tmp_path)
    steps = {r["step"]: r for r in csv.DictReader(open(tmp_path / "tables" / "text_search_final.csv"))}
    assert steps["final: other_val"]["note"] == program_tables.OTHER_NOTE.format(program="after GEPA")
    assert "scored on the val pool only" in steps["final: other_val"]["note"]
    assert steps["final: other_val"]["kept"] == "false" and steps["final: final_test"]["kept"] == "true"


def test_a_full_test_accepted_over_the_guard_says_so_with_planned_and_measured(tmp_path):
    folder = text_search_after(tmp_path, "j", [(1, 0.2, 0.28)], kept=1, final_program="after GEPA", skipped=False)
    plan_path = folder / "final" / "expected_gpu_hours.json"
    plan = json.loads(plan_path.read_text())
    plan.update(expected_full_test_gpu_hours=27.985, guard_gpu_hours=25.0,
                accepted_over_the_guard={"job": "j", "up_to_gpu_hours": 32.0})
    plan_path.write_text(json.dumps(plan))
    program_tables.build(tmp_path)
    steps = {r["step"]: r for r in csv.DictReader(open(tmp_path / "tables" / "text_search_final.csv"))}
    want = "full-test pass accepted over the guard of 25.0 GPU-hours (up to 32.0): planned 27.985, measured not yet"
    assert all(steps[f"final: {k}"]["note"] == want for k in ("final_val", "final_test_subset", "final_test"))
    assert steps["final: other_val"]["note"] == program_tables.OTHER_NOTE.format(program="before GEPA") + "; " + want
    (folder / "final" / "expected_full_test_measured.json").write_text(json.dumps({"expected_full_test_gpu_hours_measured": 28.4}))
    program_tables.build(tmp_path)
    row = next(r for r in csv.DictReader(open(tmp_path / "tables" / "program_search_winners.csv")) if r["variant"] == "B")
    assert row["final_passes"].endswith("(up to 32.0): planned 27.985, measured 28.4")
    plan.pop("accepted_over_the_guard")
    plan_path.write_text(json.dumps(plan))
    program_tables.build(tmp_path)
    steps = {r["step"]: r for r in csv.DictReader(open(tmp_path / "tables" / "text_search_final.csv"))}
    assert steps["final: final_test"]["note"] == ""                  # within the guard, no mark


def test_a_joined_full_test_without_a_constant_of_its_own_is_marked_from_the_exported_checks(tmp_path):
    """Such a record has no constant_rmse, so the row takes it from records/test_t_full_checks.json."""
    runs = {"final_val": {"state": "done", "rmse": 0.28, "n": 2000}, "final_test_subset": {"state": "done", "rmse": 0.2794, "n": 2000},
            "final_test": {"state": "done", "rmse": 0.2795, "n": 18797}}
    folder = text_search_after(tmp_path, "j", [(7, 0.2794, 0.2804)], kept=7, final_program="after GEPA", skipped=True, runs=runs)
    records = folder.parent / "records"
    records.mkdir()
    (records / "test_t.json").write_text(json.dumps({"constant_rmse": 0.2802}))
    (records / "test_t_full_checks.json").write_text(json.dumps({"rmse": 0.2795, "rmse_constant": 0.2805}))
    program_tables.build(tmp_path)
    steps = {r["step"]: r for r in csv.DictReader(open(tmp_path / "tables" / "text_search_final.csv"))}
    assert steps["final: final_test"]["constant_rmse"] == "0.2805" and steps["final: final_test"]["collapsed"] == "true"
    assert steps["final: final_test_subset"]["collapsed"] == "true"
    assert steps["final: final_val"]["collapsed"] == ""                 # the pool pass has no exported record


def test_a_full_test_completed_in_two_starts_says_so_from_its_own_file(tmp_path):
    runs = {k: {"state": "done", "rmse": 0.2, "n": 2000} for k in ("final_val", "final_test_subset", "final_test")}
    folder = text_search_after(tmp_path, "j", [(1, 0.2, 0.28)], kept=1, final_program="after GEPA", skipped=False, runs=runs)
    program_tables.build(tmp_path)
    steps = {r["step"]: r for r in csv.DictReader(open(tmp_path / "tables" / "text_search_final.csv"))}
    assert "two starts" not in steps["final: final_test"]["note"]
    (folder / "final" / "final_test_starts.json").write_text(json.dumps(
        {"n": 2, "note": "full test completed in two starts: part 1 kept, three parts in a second start"}))
    program_tables.build(tmp_path)
    steps = {r["step"]: r for r in csv.DictReader(open(tmp_path / "tables" / "text_search_final.csv"))}
    assert steps["final: final_test"]["note"] == ("full test completed in two starts: part 1 kept, three parts in a second "
                                                  "start (results/jobs/j/text_search/final/final_test_starts.json)")
    assert all("two starts" not in steps[f"final: {k}"]["note"] for k in ("final_val", "final_test_subset", "other_val"))
