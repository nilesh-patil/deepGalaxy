"""``--reopen`` of search/program_search.py and search/text_search.py, in the synthetic mode.

It is for searches in which the reply reader dropped whole generations (results/protocol_dspy_autoresearch.md,
Revision 4). The first lost generation runs from the files of its saved reply. In variant A the generation after it
keeps its rows and gets a note, in variant B the next lost one is proposed again. The rows as logged move to
rounds_lost_to_reader.jsonl, new rows carry ``ran_late`` and the winner is taken over all rounds.

Needs DSPy (the search environment), skipped elsewhere.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("dspy")

from search import program_search as ps  # noqa: E402
from search import program_synthetic as syn  # noqa: E402
from search import text_search as ts  # noqa: E402
from search.program_run import candidate_hash  # noqa: E402

A_LIMITS = ["--trial-seconds", "3", "--optimise-seconds", "3", "--score-seconds", "15"]
B_COMMON = ["--synthetic", "--workers", "2", "--record-n", "30", "--record-seconds", "60", "--train-seconds", "5"]
STUB_ENV = ("PROPOSER_CMD", "PROPOSER_CMD_IMAGES", "PROPOSER_LOG", "PROPOSER_SCRATCH", "PROPOSER_SETTING", "PROPOSER_NAME")


def loose_reply(files: list[str]) -> str:
    """A reply that the strict reader drops, with a paragraph between each heading and its file."""
    return "\n\n".join(f"### Candidate {i}: idea {i}\nBased on: new\n\nWhy this one: a paragraph of explanation.\n\n"
                       f"```python\n{text.rstrip()}\n```" for i, text in enumerate(files, 1)) + "\n"


def lost_row(round_no: int, generation: int, slot: int) -> dict:
    return {"round": round_no, "generation": generation, "slot": slot, "generation_size": 4, "candidate": None,
            "source_file": None, "state": "failed", "failure": "no file from the proposer",
            "error": "the proposer's reply held fewer files than places", "val_rmse": None, "repairs": 0}


def lines(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines(keepends=True) if line.strip()]


def kinds(calls: Path) -> list[str]:
    return [json.loads(line)["kind"] for line in calls.read_text().splitlines()] if calls.exists() else []


def lose(out: Path, generations: list[int], files: list[str], extra_replies: dict | None = None) -> dict:
    """Turn the rows of ``generations`` into places the reader left empty. The first of them gets ``files`` in a reply
    the strict reader cannot read. Returns its entry for REOPEN."""
    rows = [json.loads(line) for line in lines(out / "candidates.jsonl")]
    rows = [lost_row(r["round"], r["generation"], r["slot"]) if r["generation"] in generations else r for r in rows]
    (out / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for g in generations:
        gen = out / f"generation_{g:02d}"
        gen.mkdir(exist_ok=True)
        for f in gen.glob("slot_*"):
            f.unlink()
        (gen / "candidates.json").write_text(json.dumps([None] * 4))
        (gen / "reply_1.txt").write_text(loose_reply(files) if g == generations[0] else "a reply never run")
        (gen / "reply_2.txt").write_text(loose_reply(files) if g == generations[0] else "a second reply never run")
    for name, text in (extra_replies or {}).items():
        (out / name).write_text(text)
    notes = {str(r["round"]): "failed, no file read" for r in rows if r["generation"] in generations}
    notes["1"] = "a note on round 1"
    (out / "notes_on_rounds.json").write_text(json.dumps(notes, indent=1))
    reply = (out / f"generation_{generations[0]:02d}" / "reply_1.txt").read_bytes()
    assert ps.parse_reply(reply.decode()) == [] and len(ps.parse_reply_tolerant(reply.decode())) == 4
    return {"generations": generations, "reply_sha256": hashlib.sha256(reply).hexdigest(),
            "ids": [candidate_hash(t) for t, _, _ in ps.parse_reply_tolerant(reply.decode())]}


@pytest.fixture
def stub_env(monkeypatch, tmp_path):
    for k in STUB_ENV:
        monkeypatch.setenv(k, "unset")
        monkeypatch.delenv(k)
    monkeypatch.setenv("PYTHONPATH", str(ps.REPO))
    calls = tmp_path / "proposer_calls.jsonl"
    monkeypatch.setenv("STUB_PROPOSER_CALLS", str(calls))
    return calls


# variant A
@pytest.fixture(scope="module")
def a_reopened(tmp_path_factory):
    root = tmp_path_factory.mktemp("reopen_a")
    out = root / "search"
    calls = root / "calls.jsonl"
    with pytest.MonkeyPatch.context() as mp:
        for k in STUB_ENV:
            mp.setenv(k, "unset")
            mp.delenv(k)
        mp.setenv("PYTHONPATH", str(ps.REPO))
        mp.setenv("STUB_PROPOSER_CALLS", str(calls))
        args = ["--job", "synthetic", "--synthetic", "--out", str(out), *A_LIMITS, "--workers", "4", "--rounds", "12"]
        ps.main(args)
        files = ["# read again after the search was reopened\n" + t for t in syn.PLAN[2][:4]]
        spec = lose(out, [2], files)
        before = {"candidates": lines(out / "candidates.jsonl"), "generations": lines(out / "generations.jsonl"),
                  "winner": {p.name: p.read_bytes() for p in (out / "winner").iterdir()}, "calls": len(kinds(calls))}
        before["rows"] = [json.loads(line) for line in before["candidates"]]
        snapshot = root / "before_reopen"
        shutil.copytree(out, snapshot)
        mp.setitem(ps.REOPEN, ("synthetic", "A"), spec)
        summary = ps.main(args + ["--reopen"])
        with pytest.raises(SystemExit):   # works only once
            ps.main(args + ["--reopen"])
    return out, spec, before, summary, kinds(calls)[before["calls"]:], snapshot


def test_a_the_lost_rows_go_unchanged_into_the_side_file(a_reopened):
    out, spec, before, _, _, _ = a_reopened
    assert lines(out / "rounds_lost_to_reader.jsonl") == before["candidates"][4:8]
    assert json.loads((out / "notes_on_rounds_lost_to_reader.json").read_text()) == {
        str(n): "failed, no file read" for n in range(5, 9)}
    assert json.loads((out / "notes_on_rounds.json").read_text()) == {"1": "a note on round 1"}
    assert (out / "generation_02_lost_to_reader" / "reply_1.txt").exists()
    assert [json.loads(g)["generation"] for g in lines(out / "generations_lost_to_reader.jsonl")] == [2]
    assert [json.loads(g)["generation"] for g in lines(out / "generations.jsonl")] == [1, 2, 3]


def test_a_rounds_of_the_lost_generation_are_the_reply_files_in_order(a_reopened):
    out, spec, _, _, proposer_kinds, _ = a_reopened
    rows = [json.loads(line) for line in lines(out / "candidates.jsonl")]
    assert [r["round"] for r in rows] == list(range(1, 13))
    late = rows[4:8]
    first_versions = [json.loads((out / "generation_02" / "candidates.json").read_text())[i][0] for i in range(4)]
    assert [candidate_hash(t) for t in first_versions] == spec["ids"]
    for i, r in enumerate(late):
        assert r["ran_late"] == ps.LATE and r["generation"] == 2 and r["slot"] == i + 1
        assert r["read_by"] == ps.SECOND_READING and r["read_from"] == "generation_02_lost_to_reader/reply_1.txt"
        if not r.get("revisions"):   # a file without repairs keeps its id
            assert r["candidate"] == spec["ids"][i]
        assert r["seen"] == [x["candidate"] for x in rows[:4]]   # the history of the lost generation
    assert "generation" not in proposer_kinds   # nothing is proposed again
    assert not any(r.get("ran_late") for r in rows[:4] + rows[8:])


def test_a_the_later_generation_stays_byte_for_byte_with_a_note(a_reopened):
    out, _, before, _, _, _ = a_reopened
    new = lines(out / "candidates.jsonl")
    assert new[:4] == before["candidates"][:4]
    note = ', "note": "proposed without the results of rounds 5-8"}\n'
    for old, line in zip(before["candidates"][8:], new[8:]):
        assert line.endswith(note) and line[:-len(note)] + "}\n" == old


def test_a_the_winner_is_taken_over_all_rounds(a_reopened):
    out, _, before, summary, _, _ = a_reopened
    rows = [json.loads(line) for line in lines(out / "candidates.jsonl")]
    winner = ps.winner_of(rows)
    old = ps.winner_of(before["rows"])
    assert summary["complete"] and summary["reopened"] and summary["rounds_run"] == 12
    assert summary["winner_candidate"] == winner["candidate"] and summary["winner_round"] == winner["round"]
    assert summary["winner_changed"] == (winner["candidate"] != old["candidate"])
    assert summary["rounds_ran_late"] == [5, 6, 7, 8] and summary["rounds_lost_to_reader"] == 4
    rec = json.loads((out / "reopened.json").read_text())
    assert rec["state"] == "done" and rec["files"] and not (out / ps.REOPEN_WORK).exists()
    if summary["winner_changed"]:
        assert {p.name: p.read_bytes() for p in (out / "winner_superseded").iterdir()} == before["winner"]
        assert (out / "winner" / "candidate.py").read_text() == (out / winner["run_folder"] / "candidate.py").read_text()
    else:
        assert not (out / "winner_superseded").exists()
        assert {p.name: p.read_bytes() for p in (out / "winner").iterdir()} == before["winner"]


def test_a_reply_that_differs_from_the_record_changes_nothing(a_reopened, tmp_path):
    _, spec, _, _, _, snapshot = a_reopened
    for wrong in ({"ids": list(reversed(spec["ids"]))}, {"reply_sha256": "0" * 64}):
        out = tmp_path / "copy"
        shutil.copytree(snapshot, out)
        listing = sorted(str(p.relative_to(out)) for p in out.rglob("*"))
        with pytest.raises(SystemExit, match="nothing changed"):
            ps.reopen_prepare(out, dict(spec, **wrong))
        assert sorted(str(p.relative_to(out)) for p in out.rglob("*")) == listing
        shutil.rmtree(out)


def test_a_winner_change_keeps_the_earlier_winner_folder(a_reopened, tmp_path, stub_env):
    """Forces a change by recording an earlier winner that is not among the candidates."""
    _, spec, _, _, _, snapshot = a_reopened
    out = tmp_path / "copy"
    shutil.copytree(snapshot, out)
    rec = ps.reopen_prepare(out, spec)
    rec["winner_before"] = {"round": 1, "candidate": "not-a-candidate", "val_rmse": 0.0}
    (out / "reopened.json").write_text(json.dumps(rec))
    old_winner = {p.name: p.read_bytes() for p in (out / "winner").iterdir()}
    search = ps.Search(argparse.Namespace(
        job="synthetic", out=str(out), synthetic=True, workers=1, max_hours=1, first_zone=0, synthetic_pool=60,
        unparsed_share=0.1, val_n=300, trial_n=20, trial_seconds=3, optimise_seconds=3, score_seconds=15,
        rounds=12, generation_size=4, given=ps.GIVEN_FILE, generations=None, reopen=False))
    search.reopen = rec
    shutil.copyfile(out / "candidates.jsonl", out / "lost_copy.jsonl")
    work = [json.loads(line) for line in lines(out / "candidates.jsonl")]
    late = [dict(r, state="done", val_rmse=0.5, candidate=f"late{r['round']}", ran_late=ps.LATE,
                 run_folder=work[0].get("run_folder") or "round_01/run", seconds={"score": 1.0}, val_n=300)
            for r in work if r["generation"] == 2]
    with open(out / ps.REOPEN_WORK, "a") as fh:
        for r in late:
            fh.write(json.dumps(r) + "\n")
    try:
        summary = search.finish_reopened([json.loads(line) for line in lines(out / ps.REOPEN_WORK)])
    finally:
        search.close()
    assert summary["winner_changed"] is True
    assert {p.name: p.read_bytes() for p in (out / "winner_superseded").iterdir()} == old_winner
    assert (out / "winner").is_dir()


# variant B
@pytest.fixture(scope="module")
def b_reopened(tmp_path_factory):
    root = tmp_path_factory.mktemp("reopen_b")
    out = root / "run"
    calls = root / "calls.jsonl"
    with pytest.MonkeyPatch.context() as mp:
        for k in STUB_ENV:
            mp.setenv(k, "unset")
            mp.delenv(k)
        mp.setenv("PYTHONPATH", str(ps.REPO))
        mp.setenv("STUB_PROPOSER_CALLS", str(calls))
        common = ["--job", "syn", "--out", str(out), *B_COMMON]
        ts.main(common + ["--rounds", "4"])
        rows = [json.loads(line) for line in lines(out / "candidates.jsonl")]
        with open(out / "candidates.jsonl", "a") as fh:   # generations 2 and 3, both lost to the reader
            for n in range(5, 13):
                fh.write(json.dumps(lost_row(n, 2 + (n - 5) // 4, (n - 5) % 4 + 1)) + "\n")
        with open(out / "generations.jsonl", "a") as fh:
            for g in (2, 3):
                fh.write(json.dumps({"generation": g, "size": 4, "rounds": list(range(4 * g - 3, 4 * g + 1))}) + "\n")
        b = syn.b_files()
        files = [f"# variant {i} read again after the search was reopened\n" + b[i % len(b)] for i in range(4)]
        spec = lose(out, [2, 3], files)
        spec["mark_running"] = True
        summary = json.loads((out / "summary.json").read_text())
        summary.update(complete=True, rounds_run=12)
        (out / "summary.json").write_text(json.dumps(summary))
        before = {"candidates": lines(out / "candidates.jsonl"), "calls": len(kinds(calls)), "rows": rows}
        snapshot = root / "before_reopen"
        shutil.copytree(out, snapshot)
        mp.setitem(ps.REOPEN, ("syn", "B"), spec)
        result = ts.main(common + ["--rounds", "12", "--reopen"])
    return out, spec, before, result, kinds(calls)[before["calls"]:], snapshot


def test_b_prepare_marks_the_search_running_and_changes_no_row(b_reopened, tmp_path):
    _, spec, before, _, _, snapshot = b_reopened
    out = tmp_path / "copy"
    shutil.copytree(snapshot, out)
    rec = ps.reopen_prepare(out, spec)
    assert lines(out / "candidates.jsonl") == before["candidates"]
    assert lines(out / ps.REOPEN_WORK) == before["candidates"][:4]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["complete"] is False and summary["reopened"] is True
    assert (out / "generation_03_lost_to_reader" / "note.txt").read_text().startswith(
        "not run: written against a history in which generation 2 had failed")
    assert (out / "generation_03_lost_to_reader" / "reply_1.txt").exists()
    assert rec["rounds"] == list(range(5, 13)) and rec["state"] == "running"
    assert ps.reopen_prepare(out, spec) == rec   # a second start goes on from the same record


def test_b_the_lost_rows_go_unchanged_into_the_side_file(b_reopened):
    out, _, before, _, _, _ = b_reopened
    assert lines(out / "rounds_lost_to_reader.jsonl") == before["candidates"][4:12]
    assert lines(out / "candidates.jsonl")[:4] == before["candidates"][:4]


def test_b_the_first_lost_generation_runs_the_reply_files_in_order(b_reopened):
    out, spec, _, result, proposer_kinds, _ = b_reopened
    rows = [json.loads(line) for line in lines(out / "candidates.jsonl")]
    assert [r["round"] for r in rows] == list(range(1, 13))
    plan = json.loads((out / "generation_02" / "candidates.json").read_text())
    assert [candidate_hash(c[0]) for c in plan] == spec["ids"]
    assert all(r["ran_late"] == ps.LATE for r in rows[4:]) and not any(r.get("ran_late") for r in rows[:4])
    assert [r["read_from"] for r in rows[4:8]] == ["generation_02_lost_to_reader/reply_1.txt"] * 4


def test_b_the_next_lost_generation_is_requested_afresh_and_sees_the_one_before(b_reopened):
    out, _, _, _, proposer_kinds, _ = b_reopened
    assert proposer_kinds.count("generation") >= 1
    request = (out / "generation_03" / "request_1.txt").read_text()
    rows = [json.loads(line) for line in lines(out / "candidates.jsonl")]
    for r in rows[4:8]:
        assert f"(round {r['round']}, generation 2)" in request
    assert "a reply never run" not in (out / "generation_03" / "reply_1.txt").read_text()
    assert all(r["generation"] == 3 for r in rows[8:])


def test_b_the_winner_is_taken_over_all_rounds(b_reopened):
    out, _, before, result, _, _ = b_reopened
    rows = [json.loads(line) for line in lines(out / "candidates.jsonl")]
    winner = ps.winner_of(rows)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["complete"] is True and summary["reopened"] is True and summary["variant"] == "B"
    assert summary["winner_candidate"] == winner["candidate"]
    assert summary["winner_changed"] == (winner["candidate"] != ps.winner_of(before["rows"])["candidate"])
    assert summary["rounds_ran_late"] == list(range(5, 13)) and "reopen_state" not in summary
