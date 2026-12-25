"""Tables of the LFM3-VL-2B ladder (``search/lfm3.py``, ``search/lfm3_export.py``) and helpers of its passes. Runs
without a model or GPU."""

import csv
import json

import numpy as np
import pytest
from PIL import Image

from search import job_folders, lfm3, lfm3_export, predictions, reproduce
from vlm import data, prompts


def test_the_closed_tables_leave_the_later_job_out(tmp_path):
    for job in ("a-job", job_folders.LATER_JOBS[0], "z-job"):
        (tmp_path / "jobs" / job / "text_search").mkdir(parents=True)
        (tmp_path / "jobs" / job / "job.json").write_text("{}")
    assert [d.name for d in job_folders.dirs(tmp_path)] == ["a-job", "z-job"]
    assert [p.parent.name for p in job_folders.glob(tmp_path, "*/job.json")] == ["a-job", "z-job"]
    assert job_folders.dirs(tmp_path / "nothing") == []


def test_values_are_stored_exactly_with_four_or_six_decimals():
    four = np.array([[0.1234, 0.0, 1.0] + [0.5] * 27, [np.nan] * 30])
    encoding, array = lfm3_export.encode(four)
    assert encoding == "e4" and array.dtype == np.int16 and array[1, 0] == lfm3_export.MISSING["e4"]
    six = four.copy()
    six[0, 0] = 0.123457
    encoding, array = lfm3_export.encode(six)
    assert encoding == "e6" and array.dtype == np.int32
    back = np.where(array == lfm3.MISSING["e6"], np.nan, array / lfm3.SCALE["e6"])
    assert np.array_equal(back, six, equal_nan=True)
    seven = four.copy()
    seven[0, 0] = 0.1234567
    with pytest.raises(AssertionError):
        lfm3_export.encode(seven)


def test_a_predictions_file_with_other_ids_is_refused(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text("".join(json.dumps({"id": g, "pred": [0.5] * 30}) + "\n" for g in ("a", "b")))
    assert lfm3_export.read_values(path, "pred", ["b", "a"]).shape == (2, 30)
    with pytest.raises(AssertionError):
        lfm3_export.read_values(path, "pred", ["a", "c"])
    path.write_text(path.read_text() + json.dumps({"id": "a", "pred": [0.5] * 30}) + "\n")
    with pytest.raises(AssertionError):
        lfm3_export.read_values(path, "pred", ["a", "b"])


def test_the_recorded_rmse_is_found_in_every_kind_of_record():
    assert lfm3.recorded_rmse({"result": {"rmse": 0.3}}, "pred") == 0.3                       # scoring pass
    assert lfm3.recorded_rmse({"result": {"grid": {"rmse": 0.34}, "expected": {"rmse": 0.33}}}, "expected") == 0.33
    assert lfm3.recorded_rmse({"results": {"raw": {"rmse": 0.18}}}, "raw") == 0.18            # decision model
    assert lfm3.recorded_rmse({"val": {"rmse": 0.19}}, "pred") == 0.19                        # training run
    assert lfm3.recorded_rmse({"result": {"grid": {"rmse": 0.34}}}, "pred") is None


def test_rows_and_named_comparisons_are_consistent():
    rows = [r["row"] for r in lfm3.ROWS]
    absent = [r for r in lfm3.ROWS if r.get("absent")]  # a reading that does not apply has a reason and no array
    assert absent and all(r["name"] is None for r in absent)
    names = [r["name"] for r in lfm3.ROWS if not r.get("absent")]
    assert len(set(rows)) == len(rows) and len(set(names)) == len(names)
    for a, b in lfm3.NAMED_PAIRS:
        assert a in rows and b in rows and a != b
        assert not {a, b} & {r["row"] for r in absent}
    exported = {name for p in lfm3_export.passes() for name in p["readings"].values()}
    assert set(names) <= exported                                   # the export writes every array the rows use
    assert {f"rung {n}" for n in "1234567"} <= {r.split(" seed")[0] for r in rows}


def test_the_comparisons_with_other_models_are_marked_as_not_in_the_protocol():
    rows = [r["row"] for r in lfm3.ROWS if not r.get("absent")]
    assert all(row in rows or row == lfm3.COMBINED_FINAL for row, _, _, _ in lfm3.OTHER_MODEL_PAIRS)
    assert all(predictions.have(job, stage, "test") for _, job, stage, _ in lfm3.OTHER_MODEL_PAIRS)
    with open(lfm3.RESULTS / "tables" / "lfm3_pairs.csv", newline="") as fh:
        table = list(csv.DictReader(fh))
    names = {name for _, _, _, name in lfm3.OTHER_MODEL_PAIRS}
    marked = [r for r in table if r["note"].startswith("not named in the protocol")]
    assert marked == [r for r in table if r["reference"] in names] == table[-len(marked):]      # at the end
    assert {(r["row"], r["reference"]) for r in marked if r["split"] == "full test"} == {
        (row, name) for row, _, _, name in lfm3.OTHER_MODEL_PAIRS}
    with open(lfm3.RESULTS / "tables" / "lfm3_combined.csv", newline="") as fh:
        last = {r["split"]: r["rmse"] for r in csv.DictReader(fh) if r["step"].startswith("6 ")}
    for r in marked:                                                 # equal to the last step of the combined table
        if r["row"] == lfm3.COMBINED_FINAL and r["split"] in last:
            assert r["rmse"] == last[r["split"]]


def test_the_tables_carry_the_protocol_columns():
    for columns in (lfm3.LADDER_COLUMNS, lfm3.PAIR_COLUMNS, lfm3.SEED_COLUMNS, lfm3.COMBINED_COLUMNS, lfm3.DRAFT_COLUMNS,
                    lfm3.CHECK_COLUMNS):
        assert columns[-2:] == ["decided_after_test_scores_seen", "protocol"]
    assert lfm3.META == {"decided_after_test_scores_seen": "yes", "protocol": "results/protocol_lfm3.md"}
    assert (reproduce.REPO / lfm3.PROTOCOL).exists()


def test_the_own_constant_is_the_mean_of_each_answer():
    pred = np.tile(np.linspace(0.0, 1.0, 30), (4, 1))
    pred[0] = 0.0
    const = lfm3.own_constant(pred)
    assert const.shape == pred.shape and np.allclose(const[0], pred.mean(axis=0)) and np.allclose(const, const[0])


def test_the_eight_symmetries_are_those_of_the_other_scorers():
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 255, size=(6, 6, 3), dtype=np.uint8))
    views = [np.asarray(v) for v in data.symmetries(image)]
    a = np.asarray(image)
    assert len(views) == 8 and np.array_equal(views[0], a)
    assert {v.tobytes() for v in views} == {np.rot90(m, k).tobytes() for m in (a, a[:, ::-1]) for k in range(4)}
    harness = pytest.importorskip("cnn.harness")
    assert [v.tobytes() for v in views] == [np.asarray(v).tobytes() for v in harness.symmetries(image)]


class _Tokens:
    """Stand-in tokenizer with one token per word. Token 7 closes the reasoning block."""
    unk_token_id = 0
    words = {1: "thinking", 2: "more", 7: "</think>", 3: "bar:", 4: "yes=10", 9: ""}

    def convert_tokens_to_ids(self, token):
        return 7 if token == "</think>" else 0

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.words[i] for i in ids if not (skip_special_tokens and i in (7, 9)))


def test_the_reply_is_what_follows_the_reasoning_block():
    tok = _Tokens()
    assert prompts.reply_after_reasoning(tok, [1, 2, 7, 3, 4, 9, 9]) == "bar: yes=10"
    assert prompts.reply_after_reasoning(tok, [1, 7, 2, 7, 3]) == "bar:"        # after the last closing mark
    assert prompts.reply_after_reasoning(tok, [1, 2, 2, 2]) is None             # never closed
    assert prompts.reply_after_reasoning(tok, [1, 7]) == ""


def _ledger(tmp_path, monkeypatch, entries):
    """Write a ledger from (VM, start hour, hours it ran or None if still running)."""
    from datetime import datetime, timedelta, timezone
    zero = datetime(2000, 1, 1, tzinfo=timezone.utc)
    rows = {}
    for vm, start, hours in entries:
        begin = zero + timedelta(hours=start)
        rows[f"{vm}|{start}"] = {"vm": vm, "start": begin.isoformat(),
                                 "stop": None if hours is None else (begin + timedelta(hours=hours)).isoformat()}
    (tmp_path / "gpu_ledger.json").write_text(json.dumps(rows))
    monkeypatch.setattr(lfm3_export, "RUNS", tmp_path)


def test_gpu_hours_are_summed_by_step_and_name_no_vm(tmp_path, monkeypatch):
    pool = f"galaxy-tb-{lfm3_export.JOB}"
    _ledger(tmp_path, monkeypatch, [
        ("galaxy-another-job", 0, 9.0), ("galaxy-lfm3-grid-d", 1, 2.0), ("galaxy-lfm3-grid-d-p0", 2, 1.5),
        ("galaxy-d1-ship", 1, 1.0), ("galaxy-d1-ship32", 3, 0.5),
        (pool, 20, 3.0), (pool, 1, 2.0), (pool + "-w2", 1, 1.0), (pool + "-w2", 20, 4.0), (pool, 30, 0.25)])
    record = lfm3_export.gpu_hours()
    hours = {r["step"]: (r["vms"], r["starts"], r["hours"]) for r in record["steps"]}
    assert hours[dict(lfm3_export.GPU_STEPS)[r"lfm3-grid-[odb](-p\d+)?"]] == (2, 2, 3.5)
    assert hours[lfm3_export.TEXT_STARTS[0]] == (2, 2, 3.0) and hours[lfm3_export.TEXT_STARTS[1]] == (2, 2, 7.0)
    assert hours[lfm3_export.TEXT_STARTS[2]] == (1, 1, 0.25)
    assert record["total_hours"] == 15.25 and record["starts_still_running"] == 0
    assert "galaxy-" not in json.dumps(record) and "2000" not in json.dumps(record)
    assert [r["step"] for r in record["steps"]].index(lfm3_export.TEXT_STARTS[0]) < len(record["steps"]) - 2


def test_gpu_hours_have_no_total_while_a_vm_runs_and_refuse_an_unknown_vm(tmp_path, monkeypatch):
    _ledger(tmp_path, monkeypatch, [("galaxy-lfm3-draft", 0, 2.0), ("galaxy-lfm3-head-s1", 1, None)])
    record = lfm3_export.gpu_hours()
    assert record["total_hours"] is None and record["hours_of_the_stopped_starts"] == 2.0
    assert record["starts_still_running"] == 1
    _ledger(tmp_path, monkeypatch, [("galaxy-lfm3-something-new", 0, 1.0)])
    with pytest.raises(SystemExit):
        lfm3_export.gpu_hours()


def test_one_pass_of_draws_gives_the_intervals_of_the_shared_functions(monkeypatch):
    from search import ladder_common
    rng = np.random.default_rng(3)
    cells = rng.integers(3, 30, size=400).astype(np.float64)
    a, b = rng.random(400) * cells, rng.random(400) * cells
    scores = lfm3.Scores()
    scores._errors.update({("a", "test"): (a, cells), ("b", "test"): (b, cells), ("a", "val_pool"): (b, cells),
                           ("a again", "test"): (a + 1e-15, cells)})
    one, both = scores.interval("a", "test"), scores.paired("a", "b", "test")
    assert ("b", "test") in scores._boots and ("a", "val_pool") not in scores._boots
    alone = ladder_common.bootstrap_rmse(a, cells)
    assert one == {k: alone[k] for k in one}
    pair = ladder_common.bootstrap_paired_rmse(a, b, cells)
    assert both == {k: pair[k] for k in both}
    same = scores.paired("a", "a again", "test")
    assert (same["delta"], same["delta_lo"], same["delta_hi"], same["share_below_zero"]) == (0.0, 0.0, 0.0, 0.0)
