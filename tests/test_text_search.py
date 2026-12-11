"""The config-and-program search, variant B (search/text_search.py, search/text_check.py), with a synthetic 2-hour run,
GEPA and final scoring.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("dspy")

from search import program_search as ps  # noqa: E402
from search import program_synthetic as syn  # noqa: E402
from search import text_search as ts  # noqa: E402
from search.program_search import REPO  # noqa: E402


@pytest.fixture(autouse=True)
def _no_switch_file_of_a_real_run(tmp_path, monkeypatch):
    """Real runs may have left switch files in runs/."""
    monkeypatch.setattr(ts, "B_SKIP_SAME", tmp_path / "no_switch_file_here")
    monkeypatch.setattr(ts, "B_HOLD_FULL_TEST", tmp_path / "no_hold_file_here")
    monkeypatch.setattr(ts, "B_ACCEPT_FULL_TEST", tmp_path / "no_accept_file_here")
from search.text_check import check_text_source  # noqa: E402

GIVEN = (REPO / ps.GIVEN_FILE).read_text()


def given_text(config='{"lr": 0.0002}'):
    return GIVEN + ts.TARGET_STAGE_D.format(config=config)


def test_the_source_check_of_a_candidate():
    good, rand, none = syn.b_files()
    assert check_text_source(good) == []
    assert any("random" in p for p in check_text_source(rand))
    assert any("target_reply" in p for p in check_text_source(none))
    assert any("CONFIG" in p for p in check_text_source(none))
    opt = good + "\n\ndef optimise(program):\n    return program\n"
    assert check_text_source(opt) and check_text_source(opt, proposal=False) == []
    assert check_text_source(good.replace('"lr": 0.0001', '"lr": 5.0'))          # outside its range
    assert check_text_source(good.replace('"lr": 0.0001', '"head_width": 64'))   # no field of variant B
    clock = good.replace("    lines = []", "    import time\n    lines = [] if time.time() else []")
    assert check_text_source(clock)
    undocumented = good.replace('    """The ten-line format with whole percentages; a question nobody was asked is left out."""\n', "")
    assert any("docstring" in p for p in check_text_source(undocumented))


def test_the_given_candidate_is_the_stage_d_file_with_its_additions_only(tmp_path):
    text = given_text()
    assert text.startswith(GIVEN) and check_text_source(text, proposal=False) == []
    path, info = ts.given_file("lfm25-vl-450m", tmp_path, None)
    assert path.read_text().startswith(GIVEN)
    assert info["program"].startswith("the single call") and info["state"] is None
    assert "round" in info["config_from"] and info["config"]["batch_size"] == 8
    assert set(info["config"]) <= set(ts.CONFIG_KEYS)
    again, _ = ts.given_file("lfm25-vl-450m", tmp_path, None)   # written once
    assert again.read_text() == path.read_text()
    cfg, source = ts.stage_b_config("qwen35-9b")
    assert cfg == {} and "default" in source


def test_the_target_reply_of_the_given_candidate():
    ns = {}
    exec(compile(given_text(), "given", "exec"), ns)
    fractions = [0.5] * 30
    fractions[3:5] = [None, None]   # nobody was asked this question
    reply = ns["target_reply"]("any request", fractions)
    assert reply == ns["target_reply"]("any request", fractions)
    assert "disk-edge-on" not in reply and "smooth-or-featured: smooth=50" in reply


@pytest.mark.parametrize("spg, r", [(0.1, 8), (1.5, 8), (2.0, 6), (4.0, 3), (6.0, 2), (30.0, 2)])
def test_readings_of_the_two_hour_run(spg, r):
    assert ts.readings_for(spg) == r


@pytest.fixture(scope="module")
def b_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("b") / "run"
    common = ["--job", "syn", "--synthetic", "--out", str(out), "--rounds", "4", "--workers", "2",
              "--record-n", "30", "--record-seconds", "60", "--train-seconds", "5"]
    summary = ts.main(common)
    two = ts.main(common + ["--two-hour", "--two-hour-seconds", "5"])
    gepa = ts.main(common + ["--gepa", "--gepa-calls", "30"])
    rows = [json.loads(line) for line in (out / "candidates.jsonl").read_text().splitlines()]
    return out, rows, summary, two, gepa


def test_a_synthetic_search(b_run):
    out, rows, summary, _, _ = b_run
    assert summary["variant"] == "B" and summary["complete"] and summary["rounds_run"] == 4
    assert summary["failed_by_reason"] == {"source check": 2}
    assert summary["winner_val_rmse"] < summary["given_val_rmse"]
    done = [r for r in rows if r["state"] == "done"]
    assert len(done) == 2 and all(r["training"]["pairs"] == r["recording"]["pairs"] > 0 for r in done)
    assert all(r["optimise"]["ran"] is False for r in done)
    assert (out / "winner" / "config.yaml").exists()


def test_training_pairs_are_the_candidates_own_target_replies(b_run):
    out, rows, _, _, _ = b_run
    winner = next(r for r in rows if r["round"] == 2)
    pairs = next(out.glob("machines/*/runs/syn/text_search/round_02/run/record/pairs.jsonl"))
    ns = {}
    exec(compile((out / winner["source_file"]).read_text(), "cand", "exec"), ns)
    from search.program_synthetic import SyntheticData

    from search.program_run import target_fractions

    data = SyntheticData(n_pool=240, n_val=620, n_train=60).split("train")
    fractions = {gid: target_fractions(t, v) for gid, t, v in zip(data.ids, data.targets, data.votes)}
    for line in pairs.read_text().splitlines():
        p = json.loads(line)
        assert p["id"].startswith("syn-r")   # training galaxies
        text = p["body"]["messages"][-1]["content"][-1]["text"]
        assert p["target"] == ns["target_reply"](text, fractions[p["id"]])
        assert all(part["image_url"] == {"ref": "galaxy"} for part in p["body"]["messages"][-1]["content"]
                   if part["type"] == "image_url")


def test_the_two_hour_run_and_gepa(b_run):
    out, _, _, two, gepa = b_run
    assert len(two["readings_scored"]) == two["readings"] == ts.readings_for(two["seconds_per_galaxy"])
    lowest = min(r["rmse"] for r in two["readings_scored"])
    assert two["kept_rmse_second_300"] == lowest
    assert two["kept_reading"] == min(r["reading"] for r in two["readings_scored"] if r["rmse"] == lowest)
    assert json.loads((out / "two_hour" / "kept" / "adapter_sha256.json").read_text()) == two["kept_adapter_sha256"]
    machine = next(out.glob("machines/*/runs/syn/text_search/two_hour/train"))
    assert sorted(p.name for p in machine.glob("reading_*")) == [f"reading_{two['kept_reading']:02d}"]
    ids = [json.loads(line)["id"] for line in (out / "gepa" / "val_predictions.jsonl").read_text().splitlines()]
    assert ids[0] == "syn-v0300" and ids[-1] == "syn-v0599" and len(ids) == 300   # the second 300
    assert isinstance(gepa["no_instruction_changed"], bool)
    assert gepa["final_program"] == ("after GEPA" if gepa["after_rmse_second_300"] <= gepa["before_rmse_second_300"]
                                     else "before GEPA")


def test_target_fractions_leave_out_questions_nobody_was_asked():
    import numpy as np

    from search.program_run import target_fractions
    from vlm.data import QUESTION_SLICES

    fractions = np.full(30, 0.5)
    votes = np.full(10, 5)
    votes[1] = 0                       # nobody was asked disk-edge-on
    fractions[QUESTION_SLICES["bar"]] = np.nan
    out = target_fractions(fractions, votes)
    assert all(v is None for v in out[QUESTION_SLICES["disk-edge-on"]])
    assert all(v is None for v in out[QUESTION_SLICES["bar"]])
    assert out[0] == 0.5 and sum(v is None for v in out) == 4


def test_the_two_recording_limits(b_run):
    """Revision 3: 20,000 galaxies or 300 s during the search, for the 2-hour run the whole split within 30 minutes."""
    from search.program_run import RECORD, RECORD_TWO_HOUR

    assert RECORD == {"n": 20000, "seconds": 300} and RECORD_TWO_HOUR == {"n": 0, "seconds": 1800}
    out, rows, _, two, _ = b_run
    for r in rows:
        if r["state"] == "done":
            assert r["recording"]["galaxies"] == 30 and r["recording"]["limit_galaxies"] == 30
            assert r["recording"]["limit_seconds"] == 60.0
    rec = two["recording"]
    assert rec["limit_galaxies"] == "the whole training split" and rec["limit_seconds"] == 1800
    assert rec["galaxies"] == 60 and not rec["stopped_at_time"]   # all synthetic training galaxies
    assert json.loads((out / "two_hour" / "plan.json").read_text())["recording"]["galaxies"] == 60


def test_the_launch_gate_reads_the_status_file_and_the_hold(tmp_path):
    status, hold = tmp_path / "status.txt", tmp_path / "b_hold"
    status.write_text("all well\n")
    assert ts.launch_gate(status, hold) == []
    status.write_text("QUESTION (automatic): the projection is past the ask line\n")
    assert ts.launch_gate(status, hold) and "automatic" in ts.launch_gate(status, hold)[0]
    status.write_text("ANSWERED, question 7\n")
    hold.write_text("")
    assert ts.launch_gate(status, hold) == ["the variant B hold marker is set"]


def test_no_new_generation_while_the_gate_is_closed(tmp_path, monkeypatch):
    """The gate is read before every generation. The search stops there and goes on once it is open."""
    status = tmp_path / "status.txt"
    status.write_text("all well\n")
    monkeypatch.setenv("GALAXY_STATUS_FILE", str(status))
    monkeypatch.setattr(ts, "B_HOLD", tmp_path / "no_hold")
    original = ts.TextSearch.after_generation

    def close_after_first(self, generation, info):
        original(self, generation, info)
        if generation == 1:
            status.write_text("QUESTION (automatic): the projection is past the ask line\n")

    monkeypatch.setattr(ts.TextSearch, "after_generation", close_after_first)
    out = tmp_path / "run"
    common = ["--job", "syn", "--synthetic", "--out", str(out), "--rounds", "6", "--generation-size", "3",
              "--workers", "2", "--record-n", "20", "--record-seconds", "60", "--train-seconds", "5"]
    first = ts.main(common)
    assert first["stopped_by_gate"] and first["rounds_run"] == 3 and not first["complete"]
    held = [json.loads(line) for line in (out / "held.jsonl").read_text().splitlines()]
    assert held[0]["before_generation"] == 2 and "automatic" in held[0]["reasons"][0]
    cost = json.loads((out / "first_generation_cost.json").read_text())
    assert cost["candidates"] == 3 and set(cost) >= {"job", "candidates", "pool_vm_hours", "gpu_hours_per_candidate",
                                                     "seconds", "workers"}
    assert set(cost["seconds"]) == {"generation", "proposer"}
    status.write_text("all well\n")
    second = ts.main(common)
    assert second["complete"] and second["rounds_run"] == 6 and not second["stopped_by_gate"]


def test_the_given_candidate_once_more_is_information_only(b_run):
    """``--given-again`` adds no row and cannot win."""
    out, rows, summary, _, _ = b_run
    before = (out / "candidates.jsonl").read_text()
    common = ["--job", "syn", "--synthetic", "--out", str(out), "--rounds", "4", "--workers", "2",
              "--record-n", "30", "--record-seconds", "60", "--train-seconds", "5"]
    again = ts.main(common + ["--given-again"])
    assert again["information"] == ts.TextSearch.GIVEN_AGAIN and "not eligible to win" in again["information"]
    assert again["state"] == "done" and again["val_rmse"] is not None
    assert json.loads((out / "given_again" / "result.json").read_text())["candidate"] == again["candidate"]
    assert (out / "candidates.jsonl").read_text() == before
    assert again["candidate"] == next(r for r in rows if r.get("given_file"))["candidate"]


def test_at_most_five_finals_start_before_the_cost_checkpoint(tmp_path, monkeypatch):
    status, hold, finals_all = tmp_path / "status.txt", tmp_path / "no_hold", tmp_path / "b_finals_all"
    status.write_text("all well\n")
    monkeypatch.setenv("GALAXY_STATUS_FILE", str(status))
    monkeypatch.setattr(ts, "B_HOLD", hold)
    runs = tmp_path / "runs"
    jobs = [f"m{i}" for i in range(7)]
    for job in jobs[:5]:
        assert ts.finals_gate(job, runs, finals_all) == []
        ts.wait_for_finals_gate(job, runs / job / "text_search", runs, finals_all, wait=0)
    assert ts.finals_started(runs) == jobs[:5]
    assert ts.finals_gate(jobs[0], runs, finals_all) == []          # already started, so it may resume
    reasons = ts.finals_gate(jobs[5], runs, finals_all)
    assert reasons and "cost checkpoint" in reasons[0]
    finals_all.write_text("")
    assert ts.finals_gate(jobs[5], runs, finals_all) == []
    status.write_text("QUESTION (automatic): the projection is past the ask line\n")
    assert "automatic" in ts.finals_gate(jobs[6], runs, finals_all)[0]   # the status file counts here too


def test_gepa_compares_before_and_after_on_the_same_galaxies(b_run, tmp_path):
    """If GEPA is scored on other galaxies than the kept reading, the program before GEPA is scored on them too."""
    import shutil

    out, _, _, two, gepa = b_run
    assert all(r["n"] == 300 and r["ids_sha256"] for r in two["readings_scored"])
    assert gepa["before_used"] == "kept reading" and gepa["same_galaxies"]
    assert gepa["kept_reading_ids"] == gepa["after_ids"] and gepa["before_again_ids"] is None
    copy = tmp_path / "run"
    shutil.copytree(out, copy)
    common = ["--job", "syn", "--synthetic", "--out", str(copy), "--rounds", "4", "--workers", "2",
              "--record-n", "30", "--record-seconds", "60", "--train-seconds", "5"]
    other = ts.main(common + ["--gepa", "--gepa-calls", "30", "--second-n", "100"])
    assert other["before_used"] == "scored again on the same galaxies" and other["same_galaxies"]
    assert other["after_ids"]["n"] == other["before_again_ids"]["n"] == 100 != other["kept_reading_ids"]["n"]
    assert other["before_again_ids"] == other["after_ids"]
    assert other["before_rmse_second_300"] != other["kept_reading_rmse"]
    assert (copy / "gepa" / "before_same_galaxies" / "record.json").exists()
    assert other["final_program"] == ("after GEPA" if other["after_rmse_second_300"] <= other["before_rmse_second_300"]
                                      else "before GEPA")


def test_the_final_splits_the_full_test_and_keeps_the_adapter(b_run, tmp_path):
    """The final on fresh machines: the kept adapter is copied there, and the full test runs in two joined parts."""
    import shutil

    out, _, _, two, _ = b_run
    copy = tmp_path / "run"
    shutil.copytree(out, copy)
    shutil.rmtree(copy / "machines")   # the adapter must come from two_hour/kept
    check = tmp_path / "final_check.json"
    check.write_text(json.dumps({"passed": True}))
    common = ["--job", "syn", "--synthetic", "--out", str(copy), "--rounds", "4", "--workers", "2",
              "--record-n", "30", "--record-seconds", "60", "--train-seconds", "5"]
    res = ts.main(common + ["--final", "--final-check", str(check), "--final-test-parts", "2"])
    runs = res["runs"]
    assert set(runs) == {"final_val", "final_test_subset", "final_test", "other_val"}
    assert all(r["state"] == "done" for r in runs.values()), runs
    assert runs["final_test"]["parts"] == 2 and runs["final_test"]["n"] == 60
    parts = json.loads((copy / "final" / "final_test" / "split_parts.json").read_text())
    assert [p["ids"] for p in parts["parts"]] == [[0, 30], [30, 60]]
    joined = json.loads((copy / "final" / "final_test" / "record.json").read_text())
    assert joined["ids_exactly_once"] and joined["split"] == "test"   # the export reads the split name
    assert joined["constant_rmse"] == joined["checks"]["rmse_constant"] and isinstance(joined["collapsed"], bool)
    cost = ts.final_cost(copy, "syn")
    assert {"recording (2-hour run)", "training (2-hour run)", "GEPA (optimise and score after)",
            "final scoring final_test"} <= {s["step"] for s in cost["steps"]}
    assert cost["vm_uptime_gpu_hours"] is None   # no cloud VMs in a synthetic run


def _reply(between: bool, tag: str) -> str:
    """A reply with four candidates. ``between`` puts a paragraph between heading and file, as some real replies do."""
    parts = []
    for i in range(1, 5):
        parts.append(f"### Candidate {i}: idea {tag}{i}\nBased on: base{i}\n\n"
                     + ("Why this one: a paragraph of explanation.\n\n" if between else "")
                     + f'```python\n"""file {tag}{i}"""\nX = {i}\n```\n')
    return "\n".join(parts)


def test_the_tolerant_reading_finds_files_the_strict_one_misses():
    loose = _reply(True, "a")
    assert ps.parse_reply(loose) == []
    found = ps.parse_reply_tolerant(loose)
    assert [r for _, r, _ in found] == ["idea a1", "idea a2", "idea a3", "idea a4"]
    assert [b for _, _, b in found] == ["base1", "base2", "base3", "base4"]
    tight = _reply(False, "b")
    assert ps.parse_reply_tolerant(tight) == ps.parse_reply(tight)


def _propose(monkeypatch, tmp_path, replies):
    from types import SimpleNamespace

    it = iter(replies)
    monkeypatch.setattr(ts, "run_proposer", lambda request, timeout=0, retries=0: next(it))
    fake = SimpleNamespace(a=SimpleNamespace(rounds=20, generation_size=4), background=lambda: "background",
                           summary_b=lambda r: "")
    gen = tmp_path / "generation_04"
    gen.mkdir()
    return ts.TextSearch.propose(fake, 4, [], gen, 4, []), gen


def test_a_generation_the_strict_reader_leaves_empty_is_filled_from_reply_1(monkeypatch, tmp_path):
    cands, gen = _propose(monkeypatch, tmp_path, [_reply(True, "a"), _reply(True, "b")])
    assert [c[1] for c in cands] == ["idea a1", "idea a2", "idea a3", "idea a4"]
    read_by = json.loads((gen / "read_by.json").read_text())
    assert len(read_by) == 4 and all(v == {"read_by": ps.SECOND_READING, "read_from": "reply_1.txt"}
                                     for v in read_by.values())


def test_a_generation_the_strict_reader_fills_is_unchanged(monkeypatch, tmp_path):
    reply = _reply(False, "s")
    cands, gen = _propose(monkeypatch, tmp_path, [reply])
    assert json.dumps(cands, indent=1) == json.dumps(ps.parse_reply(reply), indent=1)   # content of candidates.json
    assert not (gen / "read_by.json").exists() and not (gen / "reply_2.txt").exists()


def _final_files(tmp_path, same=True, unchanged=True):
    from types import SimpleNamespace

    out = tmp_path / "ts"
    (out / "winner").mkdir(parents=True)
    (out / "gepa").mkdir()
    (out / "two_hour").mkdir()
    for d in ("winner", "gepa"):
        (out / d / "candidate.py").write_text("X = 1\n")
        (out / d / "program.json").write_text('{"p": 1}' if same or d == "winner" else '{"p": 2}')
    (out / "two_hour" / "result.json").write_text(json.dumps({"kept_reading": 1, "readings_scored": [
        {"reading": 1, "seconds_score": 300.0}]}))
    (out / "gepa" / "result.json").write_text(json.dumps({"final_program": "after GEPA",
                                                          "no_instruction_changed": unchanged}))
    (out / "gepa" / "record.json").write_text(json.dumps({"seconds": {"score": 300.0}}))
    fake = SimpleNamespace(out=out, a=SimpleNamespace(second_n=300, synthetic=False, skip_same_other=True))
    fake._programs = lambda: ts.TextSearch._programs(fake)
    fake.same_programs = lambda g: ts.TextSearch.same_programs(fake, g)
    fake.split_n = lambda: ts.SPLIT_N
    return fake


@pytest.mark.parametrize("seconds_per_galaxy, within", [(4.0, True), (5.0, False)])
def test_the_guard_is_on_the_full_test_pass_alone(tmp_path, seconds_per_galaxy, within):
    """At 4 s per galaxy the full test stays under 25 GPU-hours, though all passes together do not."""
    fake = _final_files(tmp_path, same=False)
    (fake.out / "two_hour" / "result.json").write_text(json.dumps({"kept_reading": 1, "readings_scored": [
        {"reading": 1, "seconds_score": 300.0 * seconds_per_galaxy}]}))
    (fake.out / "gepa" / "record.json").write_text(json.dumps({"seconds": {"score": 300.0 * seconds_per_galaxy}}))
    exp = ts.TextSearch.expected_gpu_hours(fake)
    full = [r["expected_gpu_hours"] for r in exp["runs"] if r["split"] == "test"]
    assert len(full) == 1 and exp["expected_full_test_gpu_hours"] == full[0]
    assert exp["expected_gpu_hours"] > ts.FINAL_GUARD_GPU_HOURS   # all passes together, in both cases
    assert (full[0] <= ts.FINAL_GUARD_GPU_HOURS) is within and exp["within_guard"] is within
    assert exp["guard_on"] == "the full-test pass alone"


@pytest.mark.parametrize("same, unchanged, skipped", [(True, True, True), (False, True, False), (True, False, False)])
def test_the_other_programs_pool_pass_is_skipped_only_for_the_same_program(tmp_path, same, unchanged, skipped):
    fake = _final_files(tmp_path, same, unchanged)
    exp = ts.TextSearch.expected_gpu_hours(fake)
    others = [r for r in exp["runs"] if r["program"] == "before GEPA"]
    assert (others == []) == skipped and len(exp["runs"]) == (3 if skipped else 4)
    assert exp["skipped_runs"] == ([{"program": "before GEPA", "split": "val", "state": ts.SAME_PROGRAM,
                                     "same_as": "final_val"}] if skipped else [])
    fake.a.skip_same_other = False   # without the switch
    assert len(ts.TextSearch.expected_gpu_hours(fake)["runs"]) == 4


def test_the_marker_file_turns_the_skip_on_without_the_flag(tmp_path, monkeypatch):
    fake = _final_files(tmp_path)
    fake.a.skip_same_other = False
    marker = tmp_path / "b_skip_same_other"
    monkeypatch.setattr(ts, "B_SKIP_SAME", marker)
    assert len(ts.TextSearch.expected_gpu_hours(fake)["runs"]) == 4
    marker.write_text("")
    exp = ts.TextSearch.expected_gpu_hours(fake)
    assert len(exp["runs"]) == 3 and exp["skipped_runs"][0]["state"] == "same program as the final"


def _final_args(copy, check):
    return ["--job", "syn", "--synthetic", "--out", str(copy), "--rounds", "4", "--workers", "2", "--record-n", "30",
            "--record-seconds", "60", "--train-seconds", "5", "--final", "--final-check", str(check)]


def test_a_final_held_before_its_full_test_stops_and_resumes_with_the_passes_not_done(b_run, tmp_path, monkeypatch):
    """A job named in the hold file stops after the test-subset pass. A later --final runs only what is missing."""
    import shutil

    out = b_run[0]
    copy = tmp_path / "run"
    shutil.copytree(out, copy)
    shutil.rmtree(copy / "machines")
    check = tmp_path / "final_check.json"
    check.write_text(json.dumps({"passed": True}))
    hold = tmp_path / "b_hold_full_test"
    hold.write_text("another-job\nsyn\n")
    monkeypatch.setattr(ts, "B_HOLD_FULL_TEST", hold)
    with pytest.raises(SystemExit) as stop:
        ts.main(_final_args(copy, check))
    assert stop.value.code == ts.FULL_TEST_STOP_CODE
    res = json.loads((copy / "final" / "result.json").read_text())
    assert set(res["runs"]) == {"final_val", "final_test_subset"}
    measured = json.loads((copy / "final" / "expected_full_test_measured.json").read_text())
    assert measured["held_by_file"] and measured["stopped"] and measured["within_guard"]
    sub = res["runs"]["final_test_subset"]
    assert measured["seconds_per_galaxy_measured"] == round(sub["seconds_score"] / sub["n"], 4)
    kept = {k: (copy / "final" / k / "record.json").read_bytes() for k in ("final_val", "final_test_subset")}
    hold.write_text("another-job\n")   # released
    res2 = ts.main(_final_args(copy, check))
    assert set(res2["runs"]) == {"final_val", "final_test_subset", "final_test", "other_val"}
    assert res2["runs"]["final_val"] == res["runs"]["final_val"]
    assert all(r["state"] == "done" for r in res2["runs"].values())
    assert {k: (copy / "final" / k / "record.json").read_bytes() for k in kept} == kept   # not run again
    saved = json.loads((copy / "final" / "result.json").read_text())
    assert saved["stopped_earlier_before_full_test"]["reasons"] == ["runs/phase3/b_hold_full_test names this job"]


def test_the_measured_speed_stops_a_full_test_over_the_guard(tmp_path, monkeypatch):
    from types import SimpleNamespace

    (tmp_path / "final").mkdir()
    monkeypatch.setattr(ts, "B_HOLD_FULL_TEST", tmp_path / "none")
    fake = SimpleNamespace(out=tmp_path, a=SimpleNamespace(job="m", accept_measured_full_test=False))
    run = {"n": 18797, "seconds_per_galaxy": 3.0}
    slow = {"final_test_subset": {"state": "done", "seconds_score": 2000 * 5.0, "n": 2000}}   # 26.2 h
    fast = {"final_test_subset": {"state": "done", "seconds_score": 2000 * 4.0, "n": 2000}}   # 21.0 h
    info = ts.TextSearch.full_test_check(fake, slow, run)
    assert info["stopped"] and info["expected_full_test_gpu_hours_measured"] == round((18797 * 5 + 300) / 3600, 3)
    assert "more than 25" in info["reasons"][0]
    assert json.loads((tmp_path / "final" / "expected_full_test_measured.json").read_text()) == info
    assert not ts.TextSearch.full_test_check(fake, fast, run)["stopped"]
    assert ts.TextSearch.full_test_check(fake, {}, run)["stopped"]   # no measured speed
    fake.a.accept_measured_full_test = True
    ok = ts.TextSearch.full_test_check(fake, slow, run)
    assert not ok["stopped"] and ok["accepted_over_the_guard"]


def test_a_full_test_over_the_guard_is_accepted_only_for_the_job_named_and_up_to_its_figure(tmp_path, monkeypatch):
    """A line "<job> <GPU-hours>" in the accept file raises the limit for this job up to that figure."""
    from types import SimpleNamespace

    accept = tmp_path / "accept"
    monkeypatch.setattr(ts, "B_ACCEPT_FULL_TEST", accept)
    assert ts.accepted_ceiling("m") is None
    accept.write_text("m 32\nother x\n")
    assert ts.accepted_ceiling("m") == 32.0 and ts.accepted_ceiling("n") is None and ts.accepted_ceiling("other") is None
    plan = {"within_guard": False, "expected_full_test_gpu_hours": 27.985}
    took = ts.plan_over_the_guard(plan, "m")
    assert took["accepted_over_the_guard"] == {"job": "m", "up_to_gpu_hours": 32.0} and "accepted_over_the_guard" not in plan
    for job, hours in (("n", 27.985), ("other", 27.985), ("m", 32.5)):   # another job, a broken line, too many hours
        with pytest.raises(SystemExit, match="refused"):
            ts.plan_over_the_guard(dict(plan, expected_full_test_gpu_hours=hours), job)
    (tmp_path / "final").mkdir()
    run = {"n": 18797, "seconds_per_galaxy": 3.0}
    at28 = {"final_test_subset": {"state": "done", "seconds_score": 2000 * 5.34, "n": 2000}}   # 27.97 h
    at34 = {"final_test_subset": {"state": "done", "seconds_score": 2000 * 6.5, "n": 2000}}    # 34.0 h
    named = SimpleNamespace(out=tmp_path, a=SimpleNamespace(job="m", accept_measured_full_test=False))
    ok = ts.TextSearch.full_test_check(named, at28, run)
    assert not ok["stopped"] and ok["accepted_over_the_guard"] and ok["accepted_up_to_gpu_hours"] == 32.0
    over = ts.TextSearch.full_test_check(named, at34, run)
    assert over["stopped"] and "more than the 32.0 accepted for this job" in over["reasons"][0]
    unnamed = SimpleNamespace(out=tmp_path, a=SimpleNamespace(job="n", accept_measured_full_test=False))
    no = ts.TextSearch.full_test_check(unnamed, at28, run)
    assert no["stopped"] and not no["accepted_over_the_guard"] and no["accepted_up_to_gpu_hours"] is None


def test_a_failed_part_of_the_final_full_test_is_told_and_a_later_final_runs_only_that_part(b_run, tmp_path,
                                                                                            monkeypatch):
    """A failed part is logged and the step exits non-zero. The next --final runs only this part."""
    import shutil

    out = b_run[0]
    copy = tmp_path / "run"
    shutil.copytree(out, copy)
    for old in (copy / "final").glob("*") if (copy / "final").exists() else []:
        shutil.rmtree(old) if old.is_dir() else old.unlink()
    check = tmp_path / "final_check.json"
    check.write_text(json.dumps({"passed": True}))
    common = ["--job", "syn", "--synthetic", "--out", str(copy), "--rounds", "4", "--workers", "2",
              "--record-n", "30", "--record-seconds", "60", "--train-seconds", "5"]
    real = ts.TextSearch._final_one
    ran = []

    def broken(self, machine, served, key, run, programs, check_path, ids=None):
        ran.append((key, ids))
        if ids == (30, 60):
            raise ConnectionError("no answer from galaxy-stand-in")
        return real(self, machine, served, key, run, programs, check_path, ids)

    monkeypatch.setattr(ts.TextSearch, "_final_one", broken)
    with pytest.raises(SystemExit) as stop:
        ts.main(common + ["--final", "--final-check", str(check), "--final-test-parts", "2"])
    assert stop.value.code == 5
    parts = json.loads((copy / "final" / "final_test" / "split_parts.json").read_text())
    assert [p["state"] for p in parts["parts"]] == ["done", "failed"]
    assert "ConnectionError: no answer" in parts["parts"][1]["error"]
    assert "PART FAILED syn part 2 (full test ids 30-60)" in (copy / "part_events.log").read_text()
    ran.clear()
    monkeypatch.setattr(ts.TextSearch, "_final_one", lambda self, *a, **k: ran.append((a[2], a[-1] if len(a) > 5
                                                                                       else k.get("ids")))
                        or real(self, *a, **k))
    res = ts.main(common + ["--final", "--final-check", str(check), "--final-test-parts", "2"])
    assert ran == [("final_test", (30, 60))]
    assert res["runs"]["final_test"]["state"] == "done" and res["runs"]["final_test"]["n"] == 60
    parts = json.loads((copy / "final" / "final_test" / "split_parts.json").read_text())
    assert [p["reused"] for p in parts["parts"]] == [True, False]


def _fake_gcloud(tmp_path, monkeypatch, body: str):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gcloud").write_text("#!/usr/bin/env bash\n" + body)
    (bin_dir / "gcloud").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{__import__('os').environ['PATH']}")


@pytest.mark.parametrize("body", ["echo 'ERROR: Reauthentication failed.' >&2; exit 1\n",   # sign-in lapsed
                                  "exit 0\n",                                               # no output
                                  "echo '[]'\n"])                                           # no operation listed
def test_vm_hours_are_never_read_as_zero_when_the_cloud_does_not_answer(tmp_path, monkeypatch, body):
    _fake_gcloud(tmp_path, monkeypatch, body)
    with pytest.raises(RuntimeError, match="VM-hours of galaxy-tb-x not read"):
        ts.pool_vm_hours("tb-x")


def test_vm_hours_from_the_operations_the_cloud_lists(tmp_path, monkeypatch):
    ops = [{"operationType": "insert", "targetLink": "p/zones/z/instances/galaxy-tb-x", "endTime": "2026-01-01T00:00:00Z",
            "status": "DONE"},
           {"operationType": "delete", "targetLink": "p/zones/z/instances/galaxy-tb-x", "endTime": "2026-01-01T02:00:00Z",
            "status": "DONE"},
           {"operationType": "insert", "targetLink": "p/zones/z/instances/galaxy-tb-x-w2",
            "endTime": "2026-01-01T00:30:00Z", "status": "DONE"},
           {"operationType": "compute.instances.guestTerminate", "targetLink": "p/zones/z/instances/galaxy-tb-x-w2",
            "endTime": "2026-01-01T01:30:00Z", "status": "DONE"}]
    (tmp_path / "ops.json").write_text(json.dumps(ops))
    _fake_gcloud(tmp_path, monkeypatch, f"cat {tmp_path / 'ops.json'}\n")
    names = set()
    assert ts.pool_vm_hours("tb-x", names=names) == 3.0
    assert names == {"galaxy-tb-x", "galaxy-tb-x-w2"}
