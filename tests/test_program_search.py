"""The program search end to end with ``--synthetic`` (search/program_search.py): 20 candidates in 5 generations, with a
stub proposer, stand-in endpoints and short limits.

The loop runs in this process under an audit hook, which shows that candidate code runs on the machines only. Needs
DSPy, skipped without it.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("dspy")

from search import program_search  # noqa: E402
from search.program_check import check_source  # noqa: E402
from search.program_run import candidate_hash  # noqa: E402
from search.program_search import parse_reply, winner_of  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
# the slow file needs at least 16.9 s to score, the others about 6 s with four candidates sharing the endpoint
LIMITS = ["--trial-seconds", "3", "--optimise-seconds", "3", "--score-seconds", "15"]


def search(out: Path, *extra):
    calls = out.parent / f"{out.name}_proposer_calls.jsonl"
    env = dict(os.environ, PYTHONPATH=str(REPO), STUB_PROPOSER_CALLS=str(calls))
    for k in ("PROPOSER_CMD", "PROPOSER_CMD_IMAGES", "PROPOSER_LOG", "PROPOSER_SCRATCH"):
        env.pop(k, None)
    proc = subprocess.run([sys.executable, "-m", "search.program_search", "--job", "synthetic", "--synthetic",
                           "--out", str(out), *LIMITS, *extra], cwd=REPO, env=env, capture_output=True, text=True,
                          timeout=1500)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    rows = [json.loads(line) for line in (out / "candidates.jsonl").read_text().splitlines()]
    kinds = [json.loads(line)["kind"] for line in calls.read_text().splitlines()] if calls.exists() else []
    return rows, json.loads((out / "summary.json").read_text()), kinds


def repo_files() -> set[str]:
    """Entries of the repository root and of search/programs/, where a run must write nothing."""
    return {p.name for p in REPO.iterdir()} | {f"search/programs/{p.name}" for p in (REPO / "search" / "programs").iterdir()}


RAN_HERE: list = []      # candidate code executed in this process
WATCH: dict = {"dir": None}


def _audit(event, args):
    if WATCH["dir"] is None or event != "exec":
        return
    name = getattr(args[0], "co_filename", "") or ""
    if name.startswith(WATCH["dir"]) or name.endswith("candidate.py"):
        RAN_HERE.append(name)


sys.addaudithook(_audit)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    before = repo_files()
    out = tmp_path_factory.mktemp("loop") / "search"
    calls = out.parent / "search_proposer_calls.jsonl"
    with pytest.MonkeyPatch.context() as mp:
        for k in ("PROPOSER_CMD", "PROPOSER_CMD_IMAGES", "PROPOSER_LOG", "PROPOSER_SCRATCH", "PROPOSER_SETTING",
                  "PROPOSER_NAME"):
            mp.setenv(k, "unset")   # so that monkeypatch restores it afterwards
            mp.delenv(k)
        mp.setenv("PYTHONPATH", str(REPO))
        mp.setenv("STUB_PROPOSER_CALLS", str(calls))
        WATCH["dir"] = str(out)
        try:
            program_search.main(["--job", "synthetic", "--synthetic", "--out", str(out), *LIMITS, "--workers", "4"])
        finally:
            WATCH["dir"] = None
    rows = [json.loads(line) for line in (out / "candidates.jsonl").read_text().splitlines()]
    kinds = [json.loads(line)["kind"] for line in calls.read_text().splitlines()]
    return out, rows, json.loads((out / "summary.json").read_text()), kinds, before


def test_no_candidate_runs_in_the_driver(full):
    out = full[0]
    assert RAN_HERE == []
    # check that the hook works, by importing the winner here
    import importlib.util

    WATCH["dir"] = str(out)
    try:
        spec = importlib.util.spec_from_file_location("marker_candidate", out / "winner" / "candidate.py")
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    finally:
        WATCH["dir"] = None
    assert RAN_HERE == [str(out / "winner" / "candidate.py")]
    RAN_HERE.clear()
    for r in full[1]:
        if r.get("run_folder"):
            there = out / "machines" / r["worker"] / r["machine_folder"]
            assert (there / "record.json").exists() and (out / r["run_folder"] / "record.json").exists()
            assert (there / "record.json").read_bytes() == (out / r["run_folder"] / "record.json").read_bytes()


def test_the_proposer_reached_through_the_gate_only(full):
    out, rows, _, kinds, _ = full
    r = by_round(rows)
    assert kinds.count("optimiser") == 2 and r[12]["gate_calls"] == 2 and r[12]["gate_refused"] == 0
    log = [json.loads(line) for line in (out / "round_12" / "gate" / "calls.jsonl").read_text().splitlines()]
    assert [x["event"] for x in log] == ["open", "call", "call", "close"]
    assert all("BETTER" in x["reply"] for x in log if x["event"] == "call")
    assert r[12]["proposer_calls"]["optimise"] == 1 and r[12]["proposer_calls"]["score"] == 0
    assert all(r[k].get("gate_calls", 0) == 0 for k in r if k != 12)
    # every candidate that ran had its own token
    for k, row in r.items():
        path = out / f"round_{k:02d}" / "gate" / "calls.jsonl"
        if row.get("source_file"):
            events = [json.loads(line)["event"] for line in path.read_text().splitlines()]
            assert events[0] == "open" and events[-1] == "close"



def by_round(rows):
    return {r["round"]: r for r in rows}


def test_twenty_candidates_in_five_generations_the_given_first(full):
    out, rows, summary, kinds, _ = full
    assert [r["round"] for r in rows] == list(range(1, 21))
    assert [r["generation"] for r in rows] == [g for g in range(1, 6) for _ in range(4)]
    assert summary["complete"] and summary["generation_sizes"] == [4] * 5
    first = rows[0]
    assert first["given_file"] == "search/programs/given_stage_d.py" and first["proposer_setting"] == "given, not proposed"
    assert first["state"] == "done" and summary["given_val_rmse"] == first["val_rmse"]
    assert all(not r.get("given_file") for r in rows[1:])
    # one per generation, and a second in generation 5, where the reply repeated earlier files
    assert kinds.count("generation") == 6
    requests = sorted((out / "generation_02").glob("request_*.txt"))
    text = requests[0].read_text()
    for r in rows[:4]:   # earlier candidates are shown with their results
        assert f"Candidate {r['candidate']}" in text
    assert "constant-answer RMSE" in text
    assert "This is generation 2 of 5. Write exactly 4 new program files." in text
    assert "api.ask_probabilities" in text and "api.pool()" in text


def test_repairs_every_version_kept(full):
    out, rows, _, kinds, _ = full
    r = by_round(rows)
    assert r[3]["state"] == "done" and r[3]["check_repairs"] == 1 and r[3]["trial_repairs"] == 0
    assert "imports numpy" in r[3]["revisions"][0]["error"] and r[3]["revisions"][0]["kind"] == "source check"
    assert r[5]["state"] == "done" and r[5]["trial_repairs"] == 1 and r[5]["revisions"][0]["kind"] == "trial"
    # three versions, all refused
    assert r[6]["state"] == "failed" and r[6]["failure"] == "source check" and r[6]["check_repairs"] == 2
    assert len(r[6]["revisions"]) == 3 and r[6]["val_rmse"] is None
    for row in (r[3], r[5], r[6]):
        for rev in row["revisions"]:
            assert (out / rev["file"]).exists()
    assert kinds.count("repair") == 4
    assert len(list((out / "candidates").glob("03_v*.py"))) == 2 and len(list((out / "candidates").glob("06_v*.py"))) == 3
    for rev in r[3]["revisions"]:
        assert check_source((out / rev["file"]).read_text())


def test_failed_candidates_count_among_the_twenty(full):
    _, rows, summary, _, _ = full
    r = by_round(rows)
    assert r[8]["failure"] == "too slow to score"
    assert r[13]["failure"] == "crashed in the optimisation step"
    assert r[19]["failure"] == r[20]["failure"] == "no file from the proposer"
    assert summary["failed_by_reason"] == {"source check": 1, "too slow to score": 1,
                                           "crashed in the optimisation step": 1, "no file from the proposer": 2}
    assert sum(r["state"] == "done" for r in rows) == 15


def test_the_optimisation_step_and_the_endpoint_options_are_recorded(full):
    _, rows, _, _, _ = full
    r = by_round(rows)
    assert r[7]["optimise"]["stopped_at_limit"] and r[7]["optimise"]["program_scored"].startswith("the last program")
    assert r[10]["sample_seeds"]["score"] == [0, 1, 2]
    assert r[12]["proposer_calls"]["optimise"] >= 1 and r[12]["proposer_calls"]["score"] == 0
    assert r[4]["optimisers"] == ["LabeledFewShot"]
    for row in rows:
        if row["state"] == "done":
            assert row["val_unparsed"] > 0 and row["val_constant_rmse"] > 0 and "val_collapsed" in row
            assert row["ids_read"]["val"]["distinct_ids"] == 300


def test_the_winner_and_the_tie_rule(full):
    out, rows, summary, _, _ = full
    r = by_round(rows)
    best = min(x["val_rmse"] for x in rows if x["state"] == "done")
    tied = [x["round"] for x in rows if x["state"] == "done" and x["val_rmse"] == best]
    assert len(tied) >= 2 and tied[0] == 2          # several candidates are the same program
    assert summary["winner_round"] == 2 and summary["winner_candidate"] == r[2]["candidate"]
    assert summary["best_after_each_candidate"][0] == r[1]["val_rmse"]
    assert summary["best_after_each_candidate"][1:] == [best] * 19
    assert [x["round"] for x in rows if x.get("new_best")] == [1, 2]
    for name in ("candidate.py", "program.json", "stored_prompt.txt", "record.json"):
        assert (out / "winner" / name).exists()
    assert json.loads((out / "winner" / "record.json").read_text())["val"]["rmse"] == best
    # the rule on made-up rows
    made = [{"round": 1, "state": "done", "val_rmse": 0.2}, {"round": 2, "state": "failed", "val_rmse": None},
            {"round": 3, "state": "done", "val_rmse": 0.1}, {"round": 4, "state": "done", "val_rmse": 0.1}]
    assert winner_of(made)["round"] == 3 and winner_of(made[:2])["round"] == 1 and winner_of(made[1:2]) is None


def cli(out: Path, *extra):
    env = dict(os.environ, PYTHONPATH=str(REPO))
    env.pop("PROPOSER_CMD", None)
    return subprocess.run([sys.executable, "-m", "search.program_search", "--job", "synthetic", "--synthetic",
                           "--out", str(out), *LIMITS, *extra], cwd=REPO, env=env, capture_output=True, text=True,
                          timeout=900)


def test_the_winner_scored_on_a_named_split_on_a_machine(full, tmp_path):
    out, _, summary, _, _ = full
    copy = tmp_path / "search"
    shutil.copytree(out, copy)
    proc = cli(copy, "--score-winner", "val", "--n", "300", "--workers", "1")
    rec = json.loads(proc.stdout.strip().splitlines()[-1])
    assert rec["state"] == "done" and rec["result"]["rmse"] == summary["winner_val_rmse"]
    assert rec["model_calls"]["score"] == 300 and rec["worker"] == "synthetic-1"
    for check in (None, {"passed": False}, {"passed": True, "candidate": "000000000000"}):
        extra = []
        if check is not None:
            (tmp_path / "check.json").write_text(json.dumps(check))
            extra = ["--winner-check", str(tmp_path / "check.json")]
        proc = cli(copy, "--score-winner", "test_subset", *extra)
        assert proc.returncode != 0 and "refused" in proc.stderr
        assert not (copy / "scored_test_subset").exists()
    winner_hash = candidate_hash((copy / "winner" / "candidate.py").read_text())
    (tmp_path / "check.json").write_text(json.dumps({"passed": True, "candidate": winner_hash}))
    proc = cli(copy, "--score-winner", "test_subset", "--winner-check", str(tmp_path / "check.json"))
    rec = json.loads(proc.stdout.strip().splitlines()[-1])
    assert rec["state"] == "done" and rec["split"] == "test_subset" and rec["result"]["n_galaxies"] == 40
    assert rec["ids_read"]["test_subset"]["in_test_subset"] == 40
    assert (copy / "scored_test_subset" / "predictions.jsonl").exists()
    assert (copy / "machines" / "synthetic-1" / "runs" / "synthetic" / "program_search" / "scored_test_subset" /
            "out" / "record.json").exists()


def test_side_by_side_and_one_after_another(full, tmp_path):
    out, rows, _, _, _ = full
    assert all(r["placement"] == "side by side on 4 machines" for r in rows)
    assert {r["worker"] for r in rows if r["generation"] == 1} == {f"synthetic-{i}" for i in range(1, 5)}
    rows1, summary1, _ = search(tmp_path / "one", "--workers", "1", "--rounds", "4")
    assert [r["placement"] for r in rows1] == ["one after another on 1 machine"] * 4
    assert {r["worker"] for r in rows1} == {"synthetic-1"}
    assert [r["val_rmse"] for r in rows1] == [r["val_rmse"] for r in rows[:4]]   # the placement changes no score


def test_resume_after_an_interruption_asks_the_proposer_nothing_again(full, tmp_path):
    out, rows, summary, _, _ = full
    copy = tmp_path / "search"
    shutil.copytree(out, copy)
    # interrupted in generation 4, with one place finished
    lines = (copy / "candidates.jsonl").read_text().splitlines()
    (copy / "candidates.jsonl").write_text("\n".join(lines[:12]) + "\n")
    (copy / "generations.jsonl").write_text("\n".join((copy / "generations.jsonl").read_text().splitlines()[:3]) + "\n")
    for name in ("slot_3.json", "slot_4.json", "slot_3_progress.json", "slot_4_progress.json"):
        (copy / "generation_04" / name).unlink()
    shutil.rmtree(copy / "generation_05")
    (copy / "summary.json").unlink()
    rows2, summary2, kinds = search(copy, "--workers", "4")
    assert kinds.count("generation") == 2 and kinds.count("repair") == 0     # both for generation 5
    assert [r["round"] for r in rows2] == list(range(1, 21))
    keys = ("candidate", "state", "failure", "val_rmse", "repairs")
    assert [[r.get(k) for k in keys] for r in rows2] == [[r.get(k) for k in keys] for r in rows]
    assert summary2["winner_round"] == summary["winner_round"]
    adopted = [json.loads(line)["adopted"] for line in (copy / "generations.jsonl").read_text().splitlines()]
    assert adopted == [False, False, False, True, False]


def test_parse_reply():
    reply = ("Some words.\n### Candidate 1: first idea\nBased on: abc123\n```python\nIDEA = 'a'\n```\n"
             "### Candidate 2: second\n```py\nIDEA = 'b'\n```\n### Candidate 3: no code\n")
    assert parse_reply(reply) == [("IDEA = 'a'\n", "first idea", "abc123"), ("IDEA = 'b'\n", "second", "new")]


def test_the_runs_wrote_nothing_into_the_repository(full):
    """Has to be the last test that uses ``full``."""
    *_, before = full
    assert repo_files() - before == set()


def test_the_idle_rule_deletes_only_unheld_workers_after_ten_minutes(tmp_path):
    from search.program_search import IdleRule

    class FakePool:
        dir = tmp_path

        def __init__(self):
            self.vms = {n: ("z", "RUNNING") for n in ("ps-j", "ps-j-w2", "ps-j-w3", "ps-j-w4")}
            self.deleted = []

        def members(self):
            return dict(self.vms)

        def take(self, want):
            assert not any((tmp_path / "reserved" / n).exists() for n in ("ps-j-w2", "ps-j-w3"))
            return ["ps-j", "ps-j-w2", "ps-j-w3"][:want]

        def delete(self, names):
            self.deleted += names
            for n in names:
                self.vms.pop(n)

    now = [0.0]
    pool = FakePool()
    rule = IdleRule(pool, "ps-j", limit=600, clock=lambda: now[0])
    assert rule.sweep() == []                              # w2 to w4 are idle from now
    got = rule.take(pool.take, 3)                          # holds the first VM, w2 and w3
    now[0] = 700
    assert rule.sweep() == ["ps-j-w4"]                     # idle for 700 s
    now[0] = 5000
    assert rule.sweep() == []                              # held workers stay
    rule.release(got)
    now[0] = 5500
    assert rule.sweep() == []
    now[0] = 5600
    assert rule.sweep() == ["ps-j-w2", "ps-j-w3"]          # the first VM stays
    assert pool.deleted == ["ps-j-w4", "ps-j-w2", "ps-j-w3"] and "ps-j" in pool.vms
    assert not list((tmp_path / "reserved").iterdir())


def test_a_late_worker_joins_only_when_nobody_holds_it(tmp_path):
    from search.program_search import IdleRule

    class FakePool:
        dir = tmp_path
        up = ["ps-j"]

        def free(self):
            return list(self.up)

        def take(self, want):
            return self.free()[:want]

    pool = FakePool()
    rule = IdleRule(pool, "ps-j")
    assert rule.take(pool.take, 4) == ["ps-j"]       # the only VM ready
    assert rule.join_late(3) == []
    pool.up = ["ps-j", "ps-j-w2", "ps-j-w3"]
    assert rule.join_late(1) == ["ps-j-w2"]          # one candidate is waiting
    assert rule.join_late(3) == ["ps-j-w3"]
    assert rule.join_late(3) == [] and rule.held == {"ps-j", "ps-j-w2", "ps-j-w3"}


def test_a_generation_that_starts_during_a_deletion_gets_its_workers_made_again(tmp_path):
    """``take`` has to wait for a running deletion. Otherwise VMs that are shutting down count as present."""
    import threading
    import time

    from search.program_search import IdleRule

    class SlowPool:
        dir = tmp_path

        def __init__(self):
            self.vms = {n: ("z", "RUNNING") for n in ("ps-j", "ps-j-w2", "ps-j-w3", "ps-j-w4")}
            self.made, self.grown = [], []
            self.in_delete = threading.Event()

        def members(self):
            return dict(self.vms)

        def delete(self, names):
            for n in names:
                self.vms[n] = ("z", "STOPPING")
            self.in_delete.set()
            time.sleep(0.5)
            for n in names:
                self.vms.pop(n)

        def take(self, want):   # like search/pool.py: a member that is shutting down is neither free nor made again
            missing = [n for n in ("ps-j-w2", "ps-j-w3", "ps-j-w4") if n not in self.vms]
            for n in missing[:max(0, want - 1)]:
                self.vms[n] = ("z", "RUNNING")
                self.made.append(n)
            return [n for n, (_, st) in self.vms.items() if st == "RUNNING"][:want]

        def grow(self, total):
            self.grown.append(total)

        def free(self):
            return [n for n, (_, st) in self.vms.items() if st == "RUNNING"]

    now = [0.0]
    pool = SlowPool()
    rule = IdleRule(pool, "ps-j", limit=600, clock=lambda: now[0])
    rule.sweep()
    now[0] = 700
    sweeper = threading.Thread(target=rule.sweep)
    sweeper.start()
    assert pool.in_delete.wait(5)
    got = rule.take(pool.take, 4)          # the three are shutting down
    sweeper.join()
    assert sorted(got) == ["ps-j", "ps-j-w2", "ps-j-w3", "ps-j-w4"]
    assert sorted(pool.made) == ["ps-j-w2", "ps-j-w3", "ps-j-w4"]
    rule.release(got)
    assert rule.join_late(0) == [] and pool.grown == []      # no candidate waiting
    rule.take(pool.take, 1)
    rule.join_late(2)
    assert pool.grown and pool.grown[-1] >= 3                # two waiting


def test_a_pass_cut_into_id_ranges_on_several_machines_scores_as_one_pass(full, tmp_path):
    """``--parts`` joins id ranges scored on several machines, with the result of one pass. Finished parts are kept."""
    out, _, _, _, _ = full
    copy = tmp_path / "search"
    shutil.copytree(out, copy)
    winner_hash = candidate_hash((copy / "winner" / "candidate.py").read_text())
    (tmp_path / "check.json").write_text(json.dumps({"passed": True, "candidate": winner_hash}))
    check = ["--winner-check", str(tmp_path / "check.json")]
    proc = cli(copy, "--score-winner", "test_subset", "--n", "40", *check)
    assert proc.returncode == 0, proc.stderr[-3000:]
    whole = json.loads(proc.stdout.strip().splitlines()[-1])
    whole_lines = (copy / "scored_test_subset" / "predictions.jsonl").read_text().splitlines()
    shutil.rmtree(copy / "scored_test_subset")
    proc = cli(copy, "--score-winner", "test_subset", "--n", "40", "--parts", "3", "--workers", "3", *check)
    assert proc.returncode == 0, proc.stderr[-3000:]
    rec = json.loads(proc.stdout.strip().splitlines()[-1])
    assert rec["state"] == "done" and rec["ids_exactly_once"] and rec["n_ids"] == 40
    assert rec["result"]["rmse"] == whole["result"]["rmse"] and rec["result"]["n_galaxies"] == 40
    assert (copy / "scored_test_subset" / "predictions.jsonl").read_text().splitlines() == whole_lines
    parts = json.loads((copy / "scored_test_subset" / "split_parts.json").read_text())
    assert parts["vms"] == 3 and [p["ids"] for p in parts["parts"]] == [[0, 13], [13, 27], [27, 40]]
    assert len({p["worker"] for p in parts["parts"]}) == 3 and all(p["score_seconds"] is not None for p in parts["parts"])
    again = json.loads(cli(copy, "--score-winner", "test_subset", "--n", "40", "--parts", "3", "--workers", "3",
                           *check).stdout.strip().splitlines()[-1])
    assert again["result"]["rmse"] == whole["result"]["rmse"]
    assert all(p["reused"] for p in json.loads((copy / "scored_test_subset" / "split_parts.json").read_text())["parts"])


def test_a_fetch_whose_connection_fails_is_tried_again_and_then_raises(monkeypatch):
    """A failed ssh call does not mean that there are no files."""
    import subprocess as sp

    from search import program_search as ps

    monkeypatch.setattr(ps, "READ_WAIT", 0)
    vm = object.__new__(ps.VM)
    vm.name = "x"
    answers = []

    def ssh(command, stdin=None, timeout=None):
        rc, out = answers.pop(0)
        return sp.CompletedProcess([], rc, out, b"tunnel failed")

    vm.ssh = ssh
    answers[:] = [(255, b""), (0, b"==FILE record.json\n" + __import__("base64").b64encode(b"{}") + b"\n")]
    assert vm.read("r", ("record.json",)) == {"record.json": b"{}"} and not answers
    answers[:] = [(255, b"")] * ps.READ_TRIES
    with pytest.raises(ConnectionError):
        vm.read("r", ("record.json",))
    answers[:] = [(0, b"")]
    assert vm.read("r", ("record.json",)) == {}   # the run left no files


class _PartWorkers:
    """Hands out names and records which VMs are let go."""

    def __init__(self):
        self.asked, self.dropped, self.finished = [], [], []

    def take(self, n):
        self.asked.append(n)
        return [f"vm{k}" for k in range(1, n + 1)]

    def drop(self, worker, why):
        self.dropped.append(worker)

    def part_done(self, worker):
        self.finished.append(worker)


def test_a_failed_part_lets_its_vm_go_at_once_and_the_others_go_on(tmp_path):
    """A part that fails releases its VM at once, while a slower part still runs."""
    import threading

    ranges = program_search.split_ranges(100, 4)
    assert ranges == [(0, 25), (25, 50), (50, 75), (75, 100)]
    events = tmp_path / "events.log"
    workers = _PartWorkers()
    slow_may_end = threading.Event()

    def run_part(worker, i):
        if i == 1:
            raise RuntimeError("set-up failed on galaxy-x after 2 tries")
        if i == 2:
            return {"state": "failed", "failure": "endpoint", "error": "no answer from galaxy-y"}
        assert slow_may_end.wait(10)   # ends after both failures were handled
        return {"state": "done", "seconds": {"score": 1.0}}

    def watch():
        for _ in range(500):
            if len(workers.dropped) == 2:
                slow_may_end.set()
                return
            threading.Event().wait(0.01)

    threading.Thread(target=watch).start()
    recs = program_search.run_split(ranges, lambda i: {"state": "done", "ids_range": [0, 25]} if i == 0 else None,
                                    workers.take, run_part, workers, "j", "test pass", events)
    assert workers.asked == [3]                                   # part 1 was done before
    assert [r["state"] for r in recs] == ["done", "failed", "failed", "done"]
    assert recs[0]["reused"] and "RuntimeError: set-up failed" in recs[1]["error"]
    assert sorted(workers.dropped) == ["vm1", "vm2"] and workers.finished == ["vm3"]
    lines = [ln for ln in events.read_text().splitlines() if ln.startswith("> ")]
    assert len(lines) == 2 and all(ln.startswith("> PART FAILED j part ") for ln in lines)
    assert any("part 2 (test pass ids 25-50) on galaxy-vm1: RuntimeError" in ln for ln in lines)


def test_parts_without_a_vm_are_told_as_not_run(tmp_path):
    events = tmp_path / "events.log"
    workers = _PartWorkers()
    workers.take = lambda n: ["vm1"]
    recs = program_search.run_split(program_search.split_ranges(10, 2), lambda i: None, workers.take,
                                    lambda w, i: {"state": "done"}, workers, "j", "test pass", events)
    assert [r["state"] for r in recs] == ["done", "not run"]
    assert "PART FAILED j part 2" in events.read_text()


def test_a_set_up_without_its_answer_is_checked_once_more_and_keeps_the_ssh_error():
    """Setup is tried twice. The error then holds both answers and the end of the log."""
    import subprocess as sp

    class M:
        name = "ps-j-w2"

        def __init__(self, replies):
            self.replies, self.logged = list(replies), []

        def ssh(self, command, timeout=None):
            if command.startswith("tail"):
                return sp.CompletedProcess(command, 0, b"fetch-data done\n", b"")
            return self.replies.pop(0)

        def _log(self, **row):
            self.logged.append(row)

    dropped = sp.CompletedProcess("x", 255, b"", b"Connection closed by remote host")
    ok = M([dropped, sp.CompletedProcess("x", 0, b"SETUP-RC=0\n", b"")])
    program_search.run_setup(ok, "setup")
    assert ok.logged and ok.logged[0]["first"]["ssh_exit"] == 255
    bad = M([dropped, sp.CompletedProcess("x", 0, b"SETUP-RC=1\n", b"pixi failed")])
    with pytest.raises(RuntimeError) as err:
        program_search.run_setup(bad, "setup")
    text = str(err.value)
    assert "after 2 tries" in text and "Connection closed" in text and '"setup_rc": 1' in text
    assert "fetch-data done" in text


def test_the_pool_stops_its_heartbeat_for_a_vm_whose_part_ended(monkeypatch):
    from search import pool as pool_mod

    p = object.__new__(pool_mod.Pool)
    p.not_kept_alive = set()
    waits = iter([False, True])
    p.closed = type("C", (), {"wait": lambda self, s: next(waits)})()
    monkeypatch.setattr(p.__class__, "members", lambda self: {"j": ("z", "RUNNING"), "j-w2": ("z", "RUNNING")})
    touched = []
    monkeypatch.setattr(pool_mod, "reachable", lambda vm, timeout=45: touched.append(vm) or True)
    p.stop_keep_alive("j-w2")
    p._keep_alive()
    assert touched == ["j"]


def test_a_split_pass_with_a_failed_part_writes_its_parts_exits_non_zero_and_a_rerun_runs_only_that_part(
        full, tmp_path, monkeypatch):
    out, _, _, _, _ = full
    copy = tmp_path / "search"
    shutil.copytree(out, copy)
    shutil.rmtree(copy / "scored_test_subset", ignore_errors=True)
    winner_hash = candidate_hash((copy / "winner" / "candidate.py").read_text())
    (tmp_path / "check.json").write_text(json.dumps({"passed": True, "candidate": winner_hash}))
    args = ["--job", "synthetic", "--synthetic", "--out", str(copy), *LIMITS, "--score-winner", "test_subset",
            "--n", "40", "--parts", "3", "--workers", "3", "--winner-check", str(tmp_path / "check.json")]
    real = program_search.Search._score_on
    ran = []

    def broken(self, worker, split, winner_check, n, name, ids=None):
        ran.append(name)
        if name.endswith("part_2"):
            raise RuntimeError("set-up failed on galaxy-stand-in after 2 tries")
        return real(self, worker, split, winner_check, n, name, ids)

    monkeypatch.setattr(program_search.Search, "_score_on", broken)
    with pytest.raises(SystemExit) as stop:
        program_search.main(args)
    assert stop.value.code == 5
    parts = json.loads((copy / "scored_test_subset" / "split_parts.json").read_text())
    assert [p["state"] for p in parts["parts"]] == ["done", "failed", "done"]
    assert "set-up failed" in parts["parts"][1]["error"] and parts["parts"][0]["error"] is None
    assert "PART FAILED synthetic part 2" in (copy / "part_events.log").read_text()
    assert not (copy / "scored_test_subset" / "record.json").exists()
    ran.clear()
    monkeypatch.setattr(program_search.Search, "_score_on",
                        lambda self, *a, **k: ran.append(a[4]) or real(self, *a, **k))
    rec = program_search.main(args)
    assert ran == ["scored_test_subset/part_2"]
    assert rec["state"] == "done" and rec["n_ids"] == 40 and rec["ids_exactly_once"]
    parts = json.loads((copy / "scored_test_subset" / "split_parts.json").read_text())
    assert [p["reused"] for p in parts["parts"]] == [True, False, True]


def test_a_second_start_of_the_same_split_pass_does_nothing(tmp_path):
    folder = tmp_path / "scored_test"
    with program_search.pass_lock(folder) as first:
        assert first
        with program_search.pass_lock(folder) as second:
            assert not second
    with program_search.pass_lock(folder) as again:
        assert again


class _LocalVM(program_search.VM):
    """A VM whose ssh is a local shell with its own home folder. The state calls numbered in ``lost`` fail."""

    def __init__(self, home, lost=()):
        super().__init__("job", "ps-job", "lfm25-vl-450m", "ps-job", lambda **row: None)
        self.home, self.lost, self.looks, self._ready = home, set(lost), 0, True
        (home / "galaxy").mkdir(parents=True)

    def ssh(self, command, stdin=None, timeout=600):
        import subprocess
        if command.startswith("cat "):
            self.looks += 1
            if self.looks in self.lost:
                raise ConnectionError("no answer from galaxy-ps-job")
        return subprocess.run(["bash", "-c", command], input=stdin, capture_output=True, timeout=timeout,
                              env={"HOME": str(self.home), "PATH": "/usr/bin:/bin"})


def test_a_detached_run_outlives_lost_connections(tmp_path, monkeypatch):
    from search import pool, remote
    monkeypatch.setattr(remote, "python", lambda job, args: f"bash -c {program_search.shlex.quote('sleep 1; echo scored; exit 3')}")
    monkeypatch.setattr(pool, "group_vms", lambda: {"ps-job": ("a-zone", "RUNNING")})
    vm = _LocalVM(tmp_path / "home", lost=(1, 2, 3))
    vm.run_detached(["--split", "test"], {}, "runs/part/log.txt", 30, poll=0.2)
    assert vm.looks > 3
    assert (vm.home / "galaxy/runs/part/log.txt").read_text() == "scored\n"
    assert (vm.home / "galaxy/runs/part/log.txt.rc").read_text() == "3\n"


def test_a_detached_run_on_a_vm_that_stopped_is_an_error(tmp_path, monkeypatch):
    from search import pool, remote
    monkeypatch.setattr(remote, "python", lambda job, args: "sleep 5")
    monkeypatch.setattr(pool, "group_vms", lambda: {"ps-job": ("a-zone", "TERMINATED")})
    vm = _LocalVM(tmp_path / "home", lost=range(1, 1000))
    with pytest.raises(ConnectionError, match="no longer running"):
        vm.run_detached([], {}, "runs/part/log.txt", 30, poll=0.02)


def test_a_file_is_sent_again_when_one_connection_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(program_search, "READ_WAIT", 0)
    vm = _LocalVM(tmp_path / "home")
    real, tries = vm.ssh, []

    def flaky(command, stdin=None, timeout=600):
        tries.append(command)
        return subprocess.CompletedProcess([], 255, b"", b"closed") if len(tries) < 3 else real(command, stdin, timeout)

    monkeypatch.setattr(vm, "ssh", flaky)
    vm.put("runs/part/saved/candidate.py", b"x = 1\n")
    assert len(tries) == 3 and (vm.home / "galaxy/runs/part/saved/candidate.py").read_bytes() == b"x = 1\n"
    monkeypatch.setattr(vm, "ssh", lambda *a, **k: subprocess.CompletedProcess([], 255, b"", b"closed"))
    with pytest.raises(ConnectionError, match="could not send"):
        vm.put("runs/part/saved/candidate.py", b"x = 1\n")
