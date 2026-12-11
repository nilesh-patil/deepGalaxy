"""The export of a program search (search/export.py) and its table (search/program_tables.py)."""

import json
from pathlib import Path

import pytest

export = pytest.importorskip("search.export")   # needs yaml
from search import program_tables  # noqa: E402

JOB = "qwen35-08b"


def fake_search(runs: Path) -> Path:
    src = runs / JOB / "program_search"
    (src / "candidates").mkdir(parents=True)
    (src / "candidates" / "01_v0_aaaa.py").write_text("IDEA = 'given'\n")
    (src / "candidates" / "02_v0_bbbb.py").write_text("IDEA = 'two'\n")
    rows = [
        {"round": 1, "generation": 1, "slot": 1, "candidate": "aaaa", "given_file": "search/programs/given_stage_d.py",
         "state": "done", "val_n": 300, "val_rmse": 0.25, "val_unparsed": 12, "val_constant_rmse": 0.27,
         "val_collapsed": False, "seconds": {"trial": 50.0, "optimise": 0.0, "score": 150.0},
         "model_calls": {"score": 300}, "worker": "ps-qwen35-08b", "worker_zone": "asia-east1-a",
         "placement": "side by side on 2 machines", "error": None, "optimisers": []},
        {"round": 2, "generation": 1, "slot": 2, "candidate": "bbbb", "state": "failed", "failure": "trial",
         "val_rmse": None, "worker": "ps-qwen35-08b-w2", "worker_zone": "asia-east1-c",
         "error": "Traceback ... /home/someone/galaxy/search/x.py on galaxy-ps-qwen35-08b-w2", "optimisers": ["GEPA"]},
    ]
    (src / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (src / "summary.json").write_text(json.dumps({"model": "qwen3.5-0.8b", "winner_round": 1, "complete": False}))
    (src / "machines.jsonl").write_text(json.dumps({"event": "created", "worker": "galaxy-ps-qwen35-08b", "zone": "asia-east1-a"}) + "\n")
    (src / "generation_01").mkdir()
    (src / "generation_01" / "request_1.txt").write_text("the request")
    (src / "generation_01" / "slot_1.json").write_text("{}")
    for run in ("run", "trial_v0"):
        (src / "round_01" / run).mkdir(parents=True)
        (src / "round_01" / run / "record.json").write_text(json.dumps({"state": "done", "path": "/home/someone/x"}))
        (src / "round_01" / run / "log.txt").write_text("a time stamp, a host name and a log line")
    (src / "round_01" / "gate").mkdir()
    (src / "round_01" / "gate" / "calls.jsonl").write_text(json.dumps({"event": "call", "t": 1.0}) + "\n")
    (src / "winner").mkdir()
    for name in ("candidate.py", "program.json", "record.json", "stored_prompt.txt", "val_predictions.jsonl"):
        (src / "winner" / name).write_text("{}" if name.endswith("json") else "x")
    (src / "driver.log").write_text("timestamps here")
    return src


def test_export_and_table(tmp_path):
    fake_search(tmp_path / "runs")
    assert export.export_program_search(JOB, runs=tmp_path / "runs", results=tmp_path / "results")
    out = tmp_path / "results" / "jobs" / JOB / "program_search"
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert files == ["candidates.jsonl", "candidates/01_v0_aaaa.py", "candidates/02_v0_bbbb.py",
                     "generation_01/request_1.txt", "machines.jsonl", "round_01/gate/calls.jsonl",
                     "round_01/run/record.json", "round_01/trial_v0/record.json", "summary.json",
                     "winner/candidate.py", "winner/program.json", "winner/record.json", "winner/stored_prompt.txt",
                     "winner/val_predictions.jsonl"]
    everything = "".join(p.read_text() for p in out.rglob("*") if p.is_file())
    assert "/home/" not in everything and "ps-qwen35-08b" not in everything and "someone" not in everything
    rows = [json.loads(line) for line in (out / "candidates.jsonl").read_text().splitlines()]
    assert [r["worker"] for r in rows] == ["first", "w2"] and "on w2" in rows[1]["error"]

    first = program_tables.build(tmp_path / "results").read_bytes()
    again = program_tables.build(tmp_path / "results").read_bytes()
    assert first == again
    lines = first.decode().splitlines()
    assert lines[0].split(",") == program_tables.COLUMNS and len(lines) == 3
    table = dict(zip(program_tables.COLUMNS, lines[1].split(",")))
    assert table["variant"] == "A" and table["job"] == JOB and table["model"] == "qwen3.5-0.8b"
    assert table["given"] == "true" and table["winner"] == "true" and table["seconds_per_image"] == "0.5"
    second = dict(zip(program_tables.COLUMNS, lines[2].split(",")))
    assert second["state"] == "failed" and second["failure"] == "trial" and second["optimisers"] == "GEPA"


def test_nothing_to_export(tmp_path):
    assert not export.export_program_search(JOB, runs=tmp_path / "runs", results=tmp_path / "results")


def fake_text_search(runs: Path) -> Path:
    """Variant B: the files of variant A's search under text_search/, plus training, a 2-hour run with an adapter that
    must not be copied, GEPA and the final."""
    a = fake_search(runs)
    src = runs / JOB / "text_search"
    a.rename(src)
    rows = [json.loads(line) for line in (src / "candidates.jsonl").read_text().splitlines()]
    rows[0].update(training={"pairs": 900, "steps": 120, "train_seconds": 1200.0, "last_loss": 0.4},
                   config={"lr": 0.0002, "batch_size": 8}, worker="tb-qwen35-08b")
    rows[1]["worker"] = "tb-qwen35-08b-w2"
    (src / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (src / "round_01" / "run" / "train").mkdir()
    (src / "round_01" / "run" / "train" / "record.json").write_text(json.dumps({"pairs": 900}))
    (src / "given.py").write_text("IDEA = 'given'\n")
    (src / "given.json").write_text(json.dumps({"program": "stage d"}))
    (src / "winner" / "config.yaml").write_text("lr: 0.0002\n")
    for name in ("two_hour/plan.json", "two_hour/result.json", "two_hour/kept/adapter_sha256.json",
                 "gepa/result.json", "final/expected_gpu_hours.json"):
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_text(json.dumps({"worker": "tb-qwen35-08b"}))
    (src / "two_hour" / "kept" / "adapter").mkdir()
    (src / "two_hour" / "kept" / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
    return src


def test_export_of_a_variant_b_search_and_its_table_rows(tmp_path):
    fake_text_search(tmp_path / "runs")
    assert export.export_program_search(JOB, runs=tmp_path / "runs", results=tmp_path / "results", variant="B")
    out = tmp_path / "results" / "jobs" / JOB / "text_search"
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert "round_01/run/train/record.json" in files and "given.py" in files and "winner/config.yaml" in files
    assert "two_hour/kept/adapter_sha256.json" in files and "gepa/result.json" in files
    assert not any("adapter/" in f or f.endswith((".safetensors", ".bin")) for f in files)
    everything = "".join(p.read_text() for p in out.rglob("*") if p.is_file())
    assert "tb-qwen35-08b" not in everything and "/home/" not in everything
    lines = program_tables.build(tmp_path / "results").read_text().splitlines()
    table = [dict(zip(program_tables.COLUMNS, next(__import__("csv").reader([line])))) for line in lines[1:]]
    assert [r["variant"] for r in table] == ["B", "B"]
    assert table[0]["train_pairs"] == "900" and json.loads(table[0]["config"]) == {"batch_size": 8, "lr": 0.0002}
    assert table[0]["worker"] == "first" and table[1]["worker"] == "w2"


def test_numbers_of_the_winning_programs_scored_past_the_300(tmp_path, monkeypatch):
    from vlm import data

    monkeypatch.setattr(export, "RUNS", tmp_path / "runs")
    for tag, base in (("p", "program_search/scored_"), ("t", "text_search/final/final_")):
        for split, n, rmse in (("val", len(data.read_val_ids()), 0.21), ("test_subset", len(data.read_test_subset_ids()), 0.22)):
            folder = tmp_path / "runs" / JOB / f"{base}{split}"
            folder.mkdir(parents=True)
            (folder / "record.json").write_text(json.dumps({"state": "done", "split": split, "seconds": {"score": 600.0},
                                                            "result": {"rmse": rmse + (tag == "t") / 100, "n_galaxies": n,
                                                                       "n_missing": 0}}))
            (folder / "predictions.jsonl").write_text("")
    numbers = {}
    export.program_stage_numbers(JOB, tmp_path / "out", numbers)
    assert numbers == {"p_val_pool_rmse": 0.21, "p_test_rmse": 0.22, "t_val_pool_rmse": 0.22, "t_test_rmse": 0.23}
    assert (tmp_path / "out" / "records" / "test_p.json").exists() and (tmp_path / "out" / "records" / "test_t.json").exists()
    bad = tmp_path / "runs" / JOB / "program_search" / "scored_val" / "record.json"
    bad.write_text(json.dumps({"state": "done", "split": "val", "seconds": {"score": 1.0},
                               "result": {"rmse": 0.2, "n_galaxies": 300, "n_missing": 0}}))
    with pytest.raises(AssertionError):   # 300 galaxies are not the whole validation pool
        export.program_stage_numbers(JOB, tmp_path / "out", {})


def test_a_pass_joined_from_id_ranges_names_its_split_in_split_parts(tmp_path, monkeypatch):
    """Some joined records name their split only in ``split_parts``. A joined test pass is refused unless it has every
    id once."""
    from vlm import data

    monkeypatch.setattr(export, "RUNS", tmp_path / "runs")
    folder = tmp_path / "runs" / JOB / "text_search" / "final" / "final_val"
    folder.mkdir(parents=True)
    (folder / "predictions.jsonl").write_text("")
    (folder / "record.json").write_text(json.dumps({"state": "done", "split_parts": {"split": "val"}, "ids_exactly_once": True,
                                                    "seconds": {"score": 1.0},
                                                    "result": {"rmse": 0.2, "n_galaxies": len(data.read_val_ids()), "n_missing": 0}}))
    numbers = {}
    export.program_stage_numbers(JOB, tmp_path / "out", numbers)
    assert numbers == {"t_val_pool_rmse": 0.2}
    full = tmp_path / "runs" / JOB / "text_search" / "final" / "final_test"
    full.mkdir(parents=True)
    (full / "predictions.jsonl").write_text("")
    (full / "record.json").write_text(json.dumps({"state": "done", "split_parts": {"split": "test"}, "ids_exactly_once": False,
                                                  "seconds": {"score": 1.0}, "result": {"rmse": 0.2, "n_galaxies": 18797, "n_missing": 0}}))
    with pytest.raises(AssertionError, match="not a pass over the whole test split"):
        export.program_stage_numbers(JOB, tmp_path / "out", {})


def test_an_export_keeps_the_pass_files_written_by_hand(tmp_path):
    fake_search(tmp_path / "runs")
    job_out = tmp_path / "results" / "jobs" / JOB
    (job_out / "program_search").mkdir(parents=True)
    (job_out / "program_search" / "winner_check.json").write_text('{"passed": true}')
    assert export.export_program_search(JOB, runs=tmp_path / "runs", results=tmp_path / "results")
    assert (job_out / "program_search" / "winner_check.json").read_text() == '{"passed": true}'
    assert export.kept_checks(job_out) == {"program_search/winner_check.json": b'{"passed": true}'}


def test_exported_candidate_files_are_scrubbed_and_their_rows_say_so(tmp_path, monkeypatch):
    """Home paths, the username, VM names and the project id are replaced in the exported file, and its row says that
    it differs from the file as run."""
    from search import scrub_names

    monkeypatch.setattr(scrub_names, "_PROJECT", ["proj-xyz-123"])
    src = fake_search(tmp_path / "runs")
    quoted = (f'"""failed to run command \'{Path.home()}/.pixi/bin/pixi\' on galaxy-ps-qwen35-08b-w3 '
              f'(project proj-xyz-123, /home/{Path.home().name}/x)"""\nIDEA = "two"\n')
    (src / "candidates" / "02_v1_cccc.py").write_text(quoted)
    assert export.export_program_search(JOB, runs=tmp_path / "runs", results=tmp_path / "results")
    out = tmp_path / "results" / "jobs" / JOB / "program_search"
    kept = (out / "candidates" / "02_v1_cccc.py").read_text()
    assert str(Path.home()) not in kept and Path.home().name not in kept and "proj-xyz-123" not in kept
    assert "galaxy-ps-" not in kept and "~/.pixi/bin/pixi" in kept
    assert (out / "candidates" / "01_v0_aaaa.py").read_text() == "IDEA = 'given'\n"
    rows = {r["round"]: r for r in map(json.loads, (out / "candidates.jsonl").read_text().splitlines())}
    assert "02_v1_cccc.py" in rows[2]["exported_file_scrubbed"] and "exported_file_scrubbed" not in rows[1]


def test_the_proposer_sees_no_home_path_vm_name_or_username():
    from search.program_search import for_proposer

    seen = for_proposer(f"failed to run command '{Path.home()}/.pixi/bin/pixi' on galaxy-tb-qwen35-2b-w3; "
                        f"/home/{Path.home().name}/galaxy/x.py")
    assert seen == "failed to run command '~/.pixi/bin/pixi' on the VM; ~/galaxy/x.py"


def test_the_exported_searches_in_this_repo_hold_no_username_project_or_vm_name():
    import re

    root = Path(__file__).resolve().parents[1] / "results" / "jobs"
    from search.scrub_names import project_id

    words = [w for w in (Path.home().name, str(Path.home()), project_id()) if w]
    vm = re.compile(r"\bgalaxy-(?:ps|tb|pscore)-")
    bad = []
    for folder in list(root.glob("*/program_search")) + list(root.glob("*/text_search")):
        for f in folder.rglob("*"):
            if f.is_file():
                t = f.read_text(errors="replace")
                if any(w in t for w in words) or vm.search(t):
                    bad.append(str(f.relative_to(root)))
    assert not bad, bad


def test_a_note_made_by_hand_on_a_round_is_exported_with_its_row(tmp_path):
    src = fake_search(tmp_path / "runs")
    (src / "notes_on_rounds.json").write_text(json.dumps({"2": "failed, harness: files not fetched; not the candidate's"}))
    assert export.export_program_search(JOB, runs=tmp_path / "runs", results=tmp_path / "results")
    rows = {r["round"]: r for r in map(json.loads, (tmp_path / "results" / "jobs" / JOB / "program_search" /
                                                    "candidates.jsonl").read_text().splitlines())}
    assert rows[2]["failure_note"].startswith("failed, harness") and "failure_note" not in rows[1]
