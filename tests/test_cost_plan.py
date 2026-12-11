"""The cost plan (search/cost_plan.py) on made-up records, and the times that search/stage_time.py reads from a
made-up optimiser log.
"""

import json
import re
from pathlib import Path

import pytest

from search import cost_plan, stage_time

INPUTS = {"feasibility_text_route": {"eval_images_per_second": {"m-a": 2.0, "m-b": 1.0, "m-c": 0.5}},
          "set_up": {"environment_on_a_fresh_vm_seconds": {
                         "first_vm": {"get_pixi": 1, "install_default": 1, "install_vlm": 10, "install_jax": 5, "fetch_data": 10, "check": 2},
                         "second_vm": {"get_pixi": 2, "install_default": 2, "install_vlm": 20, "install_jax": 5, "fetch_data": 20, "check": 4}},
                     "clone_from_snapshot_seconds": {"staging_low": 240, "staging_high": 300, "running_to_ready": 60},
                     "dataset_download": {"bytes": 100_000_000, "seconds": 1}}}


def put(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def stage(seconds, n=2000, load=5.0):
    return {"n": n, "batch_size": 32, "load_seconds": load, "four_bit": False,
            "predict": {"seconds": seconds, "images_per_second": round(n / seconds, 3), "batch_size": 32,
                        "new_tokens_per_image": 180.0, "prompt_tokens": 400}}


def model_job(root: Path, job: str, o: float, d: float, b: float | None, d_span: int, b_span: int | None, reading: float | None,
              kept: bool = True, params: int = 1_000_000_000):
    folder = root / "jobs" / job
    numbers = {"f_train_seconds": 7200.0, **({"b_text_round": 1} if b else {"b_note": "no text-route run in the search"})}
    put(folder / "job.json", {"model": job, "kind": "model job", "model_params": params, "numbers": numbers})
    put(folder / "records" / "test_o.json", stage(o))
    put(folder / "records" / "test_d.json", stage(d))
    if b:
        put(folder / "records" / "test_b.json", stage(b))
    optimisation = {"d": [{"finished": True, "seconds_first_to_last_log_line": d_span, "metric_calls_reached": 590,
                           "metric_calls_budget": 600, "proposer_replies": 10, "proposer_reply_seconds": 300.0}]}
    if b_span:
        optimisation["b"] = [{"finished": False, "seconds_first_to_last_log_line": 99, "metric_calls_reached": 4,
                              "metric_calls_budget": 600, "proposer_replies": 1, "proposer_reply_seconds": 1.0},
                             {"finished": True, "seconds_first_to_last_log_line": b_span, "metric_calls_reached": 596,
                              "metric_calls_budget": 600, "proposer_replies": 12, "proposer_reply_seconds": 400.0}]
    time = {"prompt_optimisation": optimisation, "text_route_reading": None, "adapter_of_stage_b": None}
    if reading:
        time["text_route_reading"] = {"run": 1, "n": 300, "seconds": reading, "images_per_second": round(300 / reading, 3),
                                      "batch_size": 64, "new_tokens_per_image": 180.0, "prompt_tokens": 420, "load_seconds": 6.0}
        time["adapter_of_stage_b"] = {"run": 1, "on_this_machine": kept, **({"bytes": 1000, "tensors": 4, "complete": True} if kept else {})}
    put(folder / "stage_time.json", time)
    rows = [{"round": 1, "state": "done", "route": "text", "train_seconds": 1200.2, "eval_seconds": 1400.0},
            {"round": 2, "state": "done", "route": "head", "train_seconds": 1200.0, "eval_seconds": 1300.0},
            {"round": 3, "state": "done", "route": "head", "eval_seconds": 50.0, "eval_seconds_note": "measured from the restart of the loop"}]
    (folder / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def plan(tmp_path, monkeypatch):
    model_job(tmp_path, "m-a", o=200.0, d=400.0, b=300.0, d_span=1000, b_span=1500, reading=60.0)
    model_job(tmp_path, "m-b", o=400.0, d=800.0, b=1000.0, d_span=1000, b_span=1200, reading=150.0, kept=False)
    model_job(tmp_path, "m-c", o=600.0, d=1600.0, b=None, d_span=2000, b_span=None, reading=None)
    folder = tmp_path / "jobs" / "s-x"
    put(folder / "job.json", {"model": "a file", "kind": "file search", "numbers": {}})
    put(folder / "gpu_time.json", {"later_runs": {
        "f_bestval": {"vm": "later-run VM 1", "training_seconds": 7500, "training_rc": 0, "scoring_seconds": 600, "scoring_rc": 0,
                      "not_included": "set-up of the VM, cache builds, speed checks and trial runs: 4000 seconds on that VM, shared by the 2 runs"},
        "shared_f_bestval": {"vm": "later-run VM 2", "training_seconds": 7700, "training_rc": 0, "scoring_seconds": 3000, "scoring_rc": 96,
                             "not_included": "set-up of the VM, cache builds, speed checks and trial runs: 2000 seconds on that VM, shared by the 1 runs"}}})
    monkeypatch.setattr(cost_plan, "RESULTS", tmp_path)
    rows = cost_plan.build(("m-a", "m-b", "m-c"), ("s-x",), INPUTS)
    return rows


def pick(rows, section, job, step):
    found = [r for r in rows if r["section"] == section and r["job"] == job and r["step"].startswith(step)]
    assert len(found) == 1, (section, job, step, [r["step"] for r in rows if r["job"] == job])
    return found[0]


def test_every_row_has_a_basis_and_says_how(plan):
    assert plan
    for r in plan:
        assert r["basis"] in ("measured", "derived", "guessed"), r
        assert r["basis_detail"], r
        assert r["counted_in_total"] in ("yes", "no"), r
        if r["basis"] == "measured":
            assert "results/" in r["basis_detail"], r


def test_a_measured_row_without_a_record_file_is_refused(plan, monkeypatch):
    real = cost_plan.row
    monkeypatch.setattr(cost_plan, "row", lambda *a, **k: {**real(*a, **k), "basis_detail": "from memory"})
    with pytest.raises(AssertionError, match="measured without a record file"):
        cost_plan.build(("m-a",), (), INPUTS)


def test_speeds_are_read_from_the_stage_records(plan):
    r = pick(plan, cost_plan.SPEEDS, "m-a", "text-route scoring speed, stage d")
    assert r["basis"] == "measured" and r["seconds_per_unit"] == pytest.approx(0.2) and r["units"] == 2000
    assert r["gpu_hours"] == pytest.approx(400 / 3600, abs=1e-4) and r["counted_in_total"] == "no"
    assert "results/jobs/m-a/records/test_d.json" in r["basis_detail"]
    r = pick(plan, cost_plan.SPEEDS, "m-a", "text-route validation reading speed")
    assert r["basis"] == "measured" and r["seconds_per_unit"] == pytest.approx(0.2) and "stage_time.json" in r["basis_detail"]


def test_a_missing_stage_b_speed_is_a_guess_scaled_from_the_feasibility_check(plan):
    # stage-b seconds per image x feasibility images/s: m-a 0.15 x 2.0 = 0.3, m-b 0.5 x 1.0 = 0.5; median 0.4
    r = pick(plan, cost_plan.SPEEDS, "m-c", "text-route scoring speed, stage b")
    assert r["basis"] == "guessed" and r["seconds_per_unit"] == pytest.approx(0.4 / 0.5)
    assert "Timing run that settles it" in r["basis_detail"] and "not a result" in r["basis_detail"]
    # readings: m-a 0.2 x 2.0 = 0.4, m-b 0.5 x 1.0 = 0.5; median 0.45
    r = pick(plan, cost_plan.SPEEDS, "m-c", "text-route validation reading speed")
    assert r["basis"] == "guessed" and r["seconds_per_unit"] == pytest.approx(0.45 / 0.5)


def test_section_1(plan):
    r = pick(plan, cost_plan.S1, "m-a", "program search")
    assert r["units"] == 20 and r["seconds_per_unit"] == 1200 and r["gpu_hours"] == pytest.approx(6.6667)
    assert r["basis"] == "derived" and "fixed by the plan" in r["basis_detail"]
    assert "1350 s" in r["note"]                            # median of 1400 and 1300, without the resumed run
    r = pick(plan, cost_plan.S1, "m-a", "VM set-up")
    # 300 + 60 up, max(1+1+10+10+2, 2+2+20+20+4) = 48 environment, 1e9 x 2 bytes at 1e8 bytes/s = 20 download, 5 load
    assert r["basis"] == "guessed" and r["seconds_per_unit"] == pytest.approx(360 + 48 + 20 + 5)
    r = pick(plan, cost_plan.S1, "m-a", "scoring on the full test split")
    assert r["units"] == 18797 and r["seconds_per_unit"] == pytest.approx(0.2) and r["basis"] == "derived"
    assert r["gpu_hours"] == pytest.approx(18797 * 0.2 / 3600, abs=1e-4)
    assert "one call per image" in r["note"]


def test_section_2(plan):
    r = pick(plan, cost_plan.S2, "m-a", "one 2-hour training run")
    assert r["gpu_hours"] == 2.0 and r["basis"] == "derived"
    r = pick(plan, cost_plan.S2, "m-a", "one validation reading of 300 images")
    assert r["basis"] == "measured" and r["seconds_per_unit"] == 60.0 and r["counted_in_total"] == "no"
    assert "60.0 readings of this size per GPU-hour" in r["note"]
    r = pick(plan, cost_plan.S2, "m-a", "one validation reading of 2,000 images")
    assert r["basis"] == "derived" and r["seconds_per_unit"] == pytest.approx(300.0)
    r = pick(plan, cost_plan.S2, "m-a", "one prompt optimisation on the kept adapter")
    # the finished attempt only: 1500 s loop + 2 x 60 s readings + 6 s load
    assert r["basis"] == "derived" and r["seconds_per_unit"] == pytest.approx(1500 + 120 + 6)
    r = pick(plan, cost_plan.S2, "m-c", "one prompt optimisation on the kept adapter")
    # stage b / stage d of the others: 1.5 and 1.2, median 1.35; 2000 x 1.35 + 2 x 300 x 0.9
    assert r["basis"] == "guessed" and r["seconds_per_unit"] == pytest.approx(2000 * 1.35 + 2 * 300 * 0.9)
    r = pick(plan, cost_plan.S2, "m-c", "scoring on the test subset")
    assert r["basis"] == "guessed" and r["seconds_per_unit"] == pytest.approx(0.8)


def test_section_3(plan):
    r = pick(plan, cost_plan.S3, "s-x", "GPU trial runs")
    assert r["gpu_hours"] == 10.0 and r["basis"] == "derived" and "cap" in r["basis_detail"]
    r = pick(plan, cost_plan.S3, "s-x", "2-hour final")
    assert r["units"] == 2 and r["seconds_per_unit"] == pytest.approx(7600) and r["basis"] == "derived"
    r = pick(plan, cost_plan.S3, "s-x", "scoring of each final")
    assert r["seconds_per_unit"] == pytest.approx(600) and "exit 96" in r["basis_detail"]   # the unfinished step is left out
    r = pick(plan, cost_plan.S3, "s-x", "VM set-up")
    assert r["seconds_per_unit"] == pytest.approx(3000) and r["gpu_hours"] == pytest.approx(6000 / 3600, abs=1e-4)


def test_section_4_and_adapters(plan):
    r = pick(plan, cost_plan.S4, "m-a", "full test, stage b")
    assert r["basis"] == "derived" and r["gpu_hours"] == pytest.approx(18797 * 0.15 / 3600, abs=1e-4) and "adapter is kept" in r["note"]
    for job in ("m-b", "m-c"):                              # m-b: the file is gone; m-c: never trained
        r = pick(plan, cost_plan.S4, job, "full test, stage b")
        assert r["gpu_hours"] is None and "adapter not kept" in r["note"] and r["counted_in_total"] == "no"
        r = pick(plan, cost_plan.S4, job, "retrain the stage-b adapter")
        assert "NOT part of the plan" in r["step"] and r["counted_in_total"] == "no" and r["basis"] == "guessed"
    for step in ("full test, the section-1 winner", "full test, the section-2 final"):
        assert pick(plan, cost_plan.S4, "m-a", step)["counted_in_total"] == "no"   # already counted in sections 1 and 2


def test_summary_adds_up(plan):
    s = cost_plan.summary(plan)
    counted = [r for r in plan if r["counted_in_total"] == "yes" and r["gpu_hours"] is not None]
    total = next(x for x in s if x["summary"] == "plan total")
    assert total["gpu_hours"] == pytest.approx(sum(r["gpu_hours"] for r in counted), abs=1e-3)
    by_basis = [x for x in s if x["summary"] == "plan total by basis"]
    assert {x["basis"] for x in by_basis} == {"measured", "derived", "guessed"}
    assert sum(x["gpu_hours"] for x in by_basis) == pytest.approx(total["gpu_hours"], abs=1e-3)
    sections = [x for x in s if x["summary"] == "section total"]
    assert sum(x["gpu_hours"] for x in sections) == pytest.approx(total["gpu_hours"], abs=1e-3)
    assert not any(r["section"] == cost_plan.SPEEDS for r in counted)
    for x in s:                                             # no dates or times of day
        assert not re.search(r"\d\d:\d\d|UTC", str(x.get("note") or ""))


def stamp(h: int, m: int, s: int) -> str:
    return f"{1:04d}/{1:02d}/{1:02d} {h:02d}:{m:02d}:{s:02d}"


def test_stage_time_reads_an_optimiser_log(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    log = runs / "j" / "b" / "log.txt"
    log.parent.mkdir(parents=True)
    log.write_text(f"{stamp(0, 0, 0)} INFO dspy: Running\nGEPA Optimization:   8%| 50/600 [elapsed]\n"
                   f"{stamp(0, 30, 15)} INFO dspy: Iteration 7: New program\n 596/600 [elapsed]\n"
                   '{"val_rmse_seed": 0.3, "val_rmse_optimised": 0.29}\n')
    (log.parent / "proposer_log.jsonl").write_text('{"seconds": 30.5}\n{"seconds": 20.0}\n')
    monkeypatch.setattr(stage_time, "RUNS", runs)
    got = stage_time.optimiser_log(log, True)
    assert got["finished"] and got["seconds_first_to_last_log_line"] == 1815
    assert (got["metric_calls_reached"], got["metric_calls_budget"], got["iterations"]) == (596, 600, 7)
    assert got["proposer_replies"] == 2 and got["proposer_reply_seconds"] == 50.5
    assert not re.search(r"\d\d:\d\d|0001/", json.dumps(got))   # elapsed seconds only


def test_stage_time_checks_an_adapter_file_by_its_header(tmp_path, monkeypatch):
    import struct

    monkeypatch.setattr(stage_time, "RUNS", tmp_path / "runs")
    header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    path = tmp_path / "runs" / "j" / "adapter_model.safetensors"
    path.parent.mkdir(parents=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 8)
    assert stage_time.adapter_state(path)["complete"] is True
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)   # cut short
    assert stage_time.adapter_state(path)["complete"] is False
    assert stage_time.adapter_state(path.with_name("gone.safetensors"))["on_this_machine"] is False


def test_first_generation_as_measured(tmp_path, monkeypatch):
    """The export keeps the number of workers and drops their names."""
    from search.text_cost import first_generation_cost

    runs_cost = {"job": "m-a", "candidates": 4, "pool_vm_hours": 1.5, "gpu_hours_per_candidate": 0.375,
                 "seconds": {"generation": 2200, "proposer": 150}, "workers": ["tb-m-a", "tb-m-a-w2", "tb-m-a-w3"],
                 "basis": "VM uptime"}
    rows = [{"generation": 1, "state": "failed"}] * 3 + [{"generation": 1, "state": "done"}, {"generation": 2, "state": "done"}]
    out = first_generation_cost(runs_cost, rows)
    assert out["workers"] == 3 and out["candidates_done"] == 1 and out["candidates_failed"] == 3
    assert "tb-" not in json.dumps(out)
    model_job(tmp_path, "m-a", o=200.0, d=400.0, b=300.0, d_span=1000, b_span=1500, reading=60.0)
    model_job(tmp_path, "m-b", o=400.0, d=800.0, b=1000.0, d_span=1000, b_span=1200, reading=150.0)
    put(tmp_path / "jobs" / "m-a" / "text_search" / "first_generation_cost.json",
        dict(out, candidates_done=0, candidates_failed=4))
    monkeypatch.setattr(cost_plan, "RESULTS", tmp_path)
    plan = cost_plan.build(("m-a", "m-b"), (), INPUTS)
    r = pick(plan, cost_plan.S2, "m-a", "config and program search: first generation as measured")
    assert r["basis"] == "measured" and r["counted_in_total"] == "no" and r["unit"] == "a candidate"
    assert r["units"] == 4 and r["seconds_per_unit"] == pytest.approx(0.375 * 3600) and r["gpu_hours"] == 1.5
    assert "results/jobs/m-a/text_search/first_generation_cost.json" in r["basis_detail"]
    assert "0 of its 4 candidates were scored and 4 failed" in r["note"] and "cost of failing" in r["note"]
    assert not [x for x in plan if x["job"] == "m-b" and "first generation" in x["step"]]
    total = [s for s in cost_plan.summary(plan) if s["summary"] == "plan total" and s["basis"] == "all"][0]
    assert total["gpu_hours"] == cost_plan.summary([x for x in plan if "first generation" not in x["step"]])[-1]["gpu_hours"]


def test_a_final_as_measured(tmp_path, monkeypatch):
    model_job(tmp_path, "m-a", o=200.0, d=400.0, b=300.0, d_span=1000, b_span=1500, reading=60.0)
    model_job(tmp_path, "m-b", o=400.0, d=800.0, b=1000.0, d_span=1000, b_span=1200, reading=150.0)
    put(tmp_path / "jobs" / "m-a" / "text_search" / "final_cost.json",
        {"job": "m-a", "steps": [{"step": "training (2-hour run)", "seconds": 7200, "gpu_hours": 2.0}],
         "gpu_hours_of_steps": 2.0, "vm_uptime_gpu_hours": 9.5, "vms": 4, "basis": "uptime"})
    monkeypatch.setattr(cost_plan, "RESULTS", tmp_path)
    plan = cost_plan.build(("m-a", "m-b"), (), INPUTS)
    r = pick(plan, cost_plan.S2, "m-a", "final (2-hour run, readings, GEPA, final scoring) as measured")
    assert r["basis"] == "measured" and r["counted_in_total"] == "no" and r["gpu_hours"] == 9.5 and r["units"] == 1
    assert "results/jobs/m-a/text_search/final_cost.json" in r["basis_detail"] and "4 VMs" in r["note"]
    assert not [x for x in plan if x["job"] == "m-b" and "as measured" in x["step"] and "final" in x["step"]]
    total = [s for s in cost_plan.summary(plan) if s["summary"] == "plan total" and s["basis"] == "all"][0]
    assert total["gpu_hours"] == cost_plan.summary([x for x in plan if "final (2-hour" not in x["step"]])[-1]["gpu_hours"]


def test_a_final_pass_in_parts_counts_its_parts_seconds(tmp_path, monkeypatch):
    """final_cost.json has the wall time of a split pass, the note adds up the seconds of its parts."""
    model_job(tmp_path, "m-a", o=200.0, d=400.0, b=300.0, d_span=1000, b_span=1500, reading=60.0)
    put(tmp_path / "jobs" / "m-a" / "text_search" / "final_cost.json",
        {"job": "m-a", "steps": [{"step": "training (2-hour run)", "seconds": 7200, "gpu_hours": 2.0},
                                 {"step": "final scoring final_test", "seconds": 3600.0, "gpu_hours": 1.0, "n": 10, "parts": 2}],
         "gpu_hours_of_steps": 3.0, "vm_uptime_gpu_hours": 9.5, "vms": 2, "basis": "uptime"})
    put(tmp_path / "jobs" / "m-a" / "text_search" / "final" / "final_test" / "split_parts.json",
        {"parts": [{"part": 1, "score_seconds": 3600.0}, {"part": 2, "score_seconds": 1800.0}]})
    monkeypatch.setattr(cost_plan, "RESULTS", tmp_path)
    r = pick(cost_plan.build(("m-a",), (), INPUTS), cost_plan.S2, "m-a", "final (2-hour run, readings, GEPA, final scoring) as measured")
    assert r["gpu_hours"] == 9.5
    assert "seconds sum to 3.5 GPU-hours" in r["note"] and "gpu_hours_of_steps (3.0)" in r["note"]
    assert "final scoring final_test 5400 s, its 2 parts' own seconds summed (wall time 3600 s, the longest part;" in r["note"]


def test_a_full_test_completed_in_two_starts_as_measured(tmp_path, monkeypatch):
    model_job(tmp_path, "m-a", o=200.0, d=400.0, b=300.0, d_span=1000, b_span=1500, reading=60.0)
    model_job(tmp_path, "m-b", o=400.0, d=800.0, b=1000.0, d_span=1000, b_span=1200, reading=150.0)
    put(tmp_path / "jobs" / "m-a" / "program_search" / "scored_test" / "full_test_cost.json",
        {"split": "test", "first_start": {"total_vm_hours": 33.67}, "second_start": {"vm_hours": 27.891},
         "total_vm_hours_both_starts": 61.561})
    monkeypatch.setattr(cost_plan, "RESULTS", tmp_path)
    plan = cost_plan.build(("m-a", "m-b"), (), INPUTS)
    r = pick(plan, cost_plan.S1, "m-a", "full-test pass of the winner, both starts, as measured")
    assert r["basis"] == "measured" and r["counted_in_total"] == "no" and r["gpu_hours"] == 61.561
    assert "results/jobs/m-a/program_search/scored_test/full_test_cost.json" in r["basis_detail"]
    assert "first start 33.67 VM-hours, lost to the set-up failure" in r["note"]
    assert "second start 27.891 VM-hours, the rerun accepted over the guard" in r["note"]
    assert not [x for x in plan if x["job"] == "m-b" and "both starts" in x["step"]]
    total = [s for s in cost_plan.summary(plan) if s["summary"] == "plan total" and s["basis"] == "all"][0]
    assert total["gpu_hours"] == cost_plan.summary([x for x in plan if "both starts" not in x["step"]])[-1]["gpu_hours"]
