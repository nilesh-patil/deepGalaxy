"""Tests of search/proposer_tables.py on made-up records and predictions."""

import json

import numpy as np

from search import proposer_tables as pt


def write_job(root, job, vals):
    folder = root / "jobs" / job
    folder.mkdir(parents=True)
    rows = []
    for i, v in enumerate(vals, start=1):
        r = {"round": i, "generation": (i + 3) // 4, "slot": 1, "state": "done" if v is not None else "failed", "val_rmse": v,
             "idea": f"idea {i}", "family": "plain-cnn", "proposer_setting": "no tools"}
        if v is None:
            r["error"] = "refused by the source check: x" if i % 2 else "Traceback: boom"
        rows.append(r)
    (folder / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_candidates_and_curves(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "RESULTS", tmp_path)
    write_job(tmp_path, "cnn-search", [0.2, None, 0.18, 0.19])
    write_job(tmp_path, "cnn-search-repeat", [0.21, 0.17, None, None])
    cands = pt.candidate_rows()
    assert [c["job"] for c in cands] == ["cnn-search"] * 4 + ["cnn-search-repeat"] * 4
    assert [c["best_val_rmse_so_far"] for c in cands[:4]] == [0.2, 0.2, 0.18, 0.18]
    assert all(c["decided_after_test_scores_seen"] == "yes" for c in cands)
    curves = pt.curve_rows(cands)
    by = {(c["network"], c["search"]): c for c in curves}
    assert by[("CNN search", "original")]["best_of_20"] == 0.18
    assert by[("CNN search", "repeat, plain proposer")]["failed_by_reason"] == \
        "failed in its training run: 1; refused by the source check: 1"
    assert by[("CNN search", "DSPy-optimised proposer")]["state"] == "not run yet"
    assert by[("transformer search", "original")]["state"] == "not run yet"


def test_comparisons_and_wording(monkeypatch):
    rng = np.random.default_rng(0)
    n = 400
    targets = rng.random((n, 30)).astype(np.float32)
    votes = np.full((n, 10), 5, dtype=np.int32)
    ids = [f"g{i:04d}" for i in range(n)]
    preds = {"cnn-search": targets + 0.10, "cnn-search-repeat": targets + 0.10, "cnn-search-dspy": targets + 0.02}
    monkeypatch.setattr(pt.predictions, "have", lambda job, stage, split: job in preds)
    monkeypatch.setattr(pt.predictions, "load", lambda job, stage, split: np.clip(preds[job], 0, 1))
    monkeypatch.setattr(pt.predictions, "ids", lambda split: ids)
    rows = pt.comparison_rows((ids, targets, votes))
    cnn = [r for r in rows if r["network"] == "CNN search"]
    primary = [r for r in cnn if r.get("role") == "primary"]
    assert len(primary) == 1 and primary[0]["split"] == "full test split" and primary[0]["weights"] == "kept"
    assert primary[0]["verdict"] == "better" and primary[0]["difference"] < 0
    same = [r for r in cnn if r.get("comparison") == "repeat, plain proposer minus original"]
    assert all(r["verdict"] == "not told apart" for r in same)
    wording = [r for r in cnn if r["kind"] == "wording"][0]
    assert wording["verdict"] == "better than the plain draws"
    tf = [r for r in rows if r["network"] == "transformer search"]
    assert all(r["state"] == "not run yet" for r in tf)
    assert all(r["decided_after_test_scores_seen"] == "yes" for r in rows)


def test_setting_note_and_instructions_not_run(tmp_path, monkeypatch):
    """The setting note is on the CNN comparisons with the original alone, and a search that has not run names its
    instructions."""
    monkeypatch.setattr(pt, "RESULTS", tmp_path)
    rec = tmp_path / "jobs" / "cnn-search-dspy" / "proposer"
    rec.mkdir(parents=True)
    (rec / "record.json").write_text(json.dumps({"chosen_candidate": 0, "instructions_used": "the starting instructions",
                                                 "states": [1] * 10, "calls_reaching_training": 60, "budget": {"train_seconds": 300},
                                                 "gpu_hours_of_those_runs": 8.8, "metric_calls": 69, "stopped_because": "x",
                                                 "candidates": 3, "mean_value_starting": 0.77, "mean_value_used": 0.77}))
    rng = np.random.default_rng(1)
    n = 200
    targets = rng.random((n, 30)).astype(np.float32)
    votes = np.full((n, 10), 5, dtype=np.int32)
    ids = [f"g{i:04d}" for i in range(n)]
    have = {"cnn-search", "cnn-search-repeat", "tf-search", "tf-search-repeat"}
    monkeypatch.setattr(pt.predictions, "have", lambda job, stage, split: job in have)
    monkeypatch.setattr(pt.predictions, "load", lambda job, stage, split: np.clip(targets + 0.05, 0, 1))
    monkeypatch.setattr(pt.predictions, "ids", lambda split: ids)
    rows = pt.comparison_rows((ids, targets, votes))
    pick = lambda net, comp: [r for r in rows if r.get("network") == net and r.get("comparison") == comp]
    for r in pick("CNN search", "repeat, plain proposer minus original"):
        assert r["state"] == "done" and "file-read tool" in r["detail"] and "not a clean measure" in r["detail"]
    for r in pick("CNN search", "DSPy-optimised proposer minus original"):
        assert r["state"] == "not run yet" and "file-read tool" in r["detail"] and pt.STARTING_KEPT in r["detail"]
    for r in pick("transformer search", "repeat, plain proposer minus original"):
        assert "file-read tool" not in r["detail"] and "spread between two plain draws" in r["detail"]
    curves = pt.curve_rows([])
    dspy = [c for c in curves if c["network"] == "CNN search" and c["search"] == "DSPy-optimised proposer"][0]
    assert dspy["state"] == "not run yet" and pt.STARTING_KEPT in dspy["detail"]
    instr = [r for r in pt.instruction_rows() if r["network"] == "CNN search"][0]
    assert instr["state"] == "done" and instr["detail"].startswith(pt.STARTING_KEPT)


def test_setting_per_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "RESULTS", tmp_path)
    write_job(tmp_path, "cnn-search", [0.2, 0.19])
    assert all(c["proposer_setting"] == "no tools" for c in pt.candidate_rows())


def test_scrub_proposer(monkeypatch):
    from pathlib import Path
    from search import scrub_names as export

    monkeypatch.setattr(export, "_PROJECT", ["acme-proj-123"])
    home = str(Path.home())
    text = (f'File "{home}/galaxy/x.py"; gcloud compute ssh galaxy-cs-trial-tf-w3 --project=acme-proj-123 --zone=asia-x1-a; '
            "galaxy-cs-trial-cnn failed; every galaxy-cs-trial-tf* VM; id acme-proj-123")
    out = export.names_out(text)
    assert "trial VM 3" in out and "trial VM 1 failed" in out and "every trial VM" in out
    assert "acme-proj-123" not in out and "--zone" not in out and "--project" not in out
    assert home not in out and Path.home().name not in out and "galaxy-cs" not in out


def test_variant_c_records_hold_no_names():
    """No user name, home path, VM name, project or zone in the stored records of the repeated searches (variant C)."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "results"
    files = [f for job in ("cnn-search-repeat", "tf-search-repeat", "cnn-search-dspy", "tf-search-dspy")
             for f in (root / "jobs" / job).rglob("*") if f.is_file() and f.suffix != ".npz"]
    files += list((root / "tables").glob("proposer_search*.csv"))
    bad = re.compile(re.escape(Path.home().name) + r"|/home/|galaxy-(cs|tf-search|cnn-search)|--project|--zone")
    found = [str(f.relative_to(root)) for f in files if bad.search(f.read_text(errors="replace"))]
    assert not found, found
