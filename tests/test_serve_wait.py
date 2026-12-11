"""Waiting for a model server on a VM (search/serve_wait.py), and the snapshot that clones are made from.

A server that dies while loading, or a VM that is gone, has to fail at once instead of after hours of polling.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from search import serve_wait as ps  # noqa: E402


class Done:
    def __init__(self, out: str, rc: int = 0):
        self.stdout, self.returncode = out.encode(), rc


class FakeVM:
    """Answers state calls from a script, and the log tail with a traceback."""

    name = "tb-fake"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def ssh(self, command, stdin=None, timeout=600):
        self.calls.append(command)
        if command.startswith("tail"):
            return Done("OSError: processor_config.json is not a valid JSON file\n")
        reply = self.replies.pop(0) if self.replies else "WAIT"
        if isinstance(reply, Exception):
            raise reply
        return Done(reply, 0 if reply else 255)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def wait(vm, **kw):
    clock = Clock()
    return ps.wait_for_server(vm, 8001, "runs/x/serve.log", "runs/x/serve.log.pid", clock=clock, sleep=clock.sleep,
                              **kw), clock


def test_a_server_that_answers_is_waited_for():
    vm = FakeVM(["WAIT\n", "WAIT\n", "UP\n"])
    seconds, _ = wait(vm)
    assert seconds == 10.0 and len(vm.calls) == 3


def test_a_server_that_exits_while_loading_fails_at_once_with_its_log():
    vm = FakeVM(["WAIT\n", "EXITED\n", "WAIT\n"])
    with pytest.raises(ConnectionError) as err:
        wait(vm)
    assert "exited before it answered" in str(err.value) and "processor_config.json" in str(err.value)
    assert len([c for c in vm.calls if not c.startswith("tail")]) == 2


def test_a_server_that_never_answers_fails_at_the_deadline():
    vm = FakeVM(["WAIT\n"] * 10_000)
    with pytest.raises(ConnectionError) as err:
        _, clock = wait(vm, deadline=600)
    assert "no answer within 600 s" in str(err.value)
    assert len(vm.calls) < 130   # about deadline / poll


def test_a_vm_gone_from_under_the_wait_fails_it():
    vm = FakeVM(["WAIT\n"] + [""] * 50)
    with pytest.raises(ConnectionError) as err:
        wait(vm)
    assert f"not reached {ps.SERVE_SSH_FAILURES} times in a row" in str(err.value)


def test_a_vm_that_does_not_answer_at_all_fails_it_too():
    vm = FakeVM([ConnectionError("no answer")] * 50)
    with pytest.raises(ConnectionError):
        wait(vm)


def test_a_missed_call_or_two_does_not_fail_a_server_on_its_way():
    vm = FakeVM(["", "WAIT\n", "", "", "WAIT\n", "UP\n"])
    seconds, _ = wait(vm)
    assert seconds == 25.0


def test_the_state_call_checks_the_process_only_when_it_was_started_here():
    assert "kill -0 $(cat runs/x/p.pid)" in ps.server_state_command(8001, "runs/x/p.pid")
    assert "EXITED" not in ps.server_state_command(8000, None)


def test_the_state_call_and_the_launch_on_a_real_shell(tmp_path):
    """An exited process gives EXITED, a live one WAIT."""
    home = tmp_path / "home"
    (home / "galaxy").mkdir(parents=True)
    env = dict(os.environ, HOME=str(home))
    launch = ps.serve_launch("sh -c 'exit 3'", "runs/x/serve.log", "runs/x/serve.log.pid")
    subprocess.run(["bash", "-c", launch], env=env, check=True)
    assert (home / "galaxy" / "runs/x/serve.log.pid").read_text().strip().isdigit()
    state = ps.server_state_command(59999, "runs/x/serve.log.pid")
    out = subprocess.run(["bash", "-c", state], env=env, capture_output=True, text=True).stdout.split()
    assert out == ["EXITED"]
    launch = ps.serve_launch("sleep 30", "runs/y/serve.log", "runs/y/serve.log.pid")
    subprocess.run(["bash", "-c", launch], env=env, check=True)
    pid = int((home / "galaxy" / "runs/y/serve.log.pid").read_text())
    try:
        out = subprocess.run(["bash", "-c", ps.server_state_command(59999, "runs/y/serve.log.pid")], env=env,
                             capture_output=True, text=True).stdout.split()
        assert out == ["WAIT"]
    finally:
        os.kill(pid, 15)


# the snapshot

def clone_dir(tmp_path, status: str, sync_ok: bool):
    """cloud/clone.sh with stand-ins for ssh.sh and gcloud that log their calls to calls.txt."""
    cloud = tmp_path / "cloud"
    cloud.mkdir()
    for name in ("clone.sh", "common.sh"):
        shutil.copy(REPO / "cloud" / name, cloud / name)
    calls = tmp_path / "calls.txt"
    (cloud / "ssh.sh").write_text(f"#!/usr/bin/env bash\necho \"ssh $*\" >> {calls}\n"
                                  + ("echo SYNCED\n" if sync_ok else "exit 255\n"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gcloud").write_text(
        "#!/usr/bin/env bash\n"
        f"echo \"gcloud $*\" >> {calls}\n"
        "case \"$*\" in\n"
        "  *'snapshots list'*) ;;\n"                                   # no snapshot yet
        "  *'instances list'*) echo asia-southeast1-a ;;\n"            # zone of the VM
        f"  *'instances describe'*) echo {status} ;;\n"
        "esac\n")
    for f in (cloud / "ssh.sh", bin_dir / "gcloud", cloud / "clone.sh"):
        f.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    return cloud, calls, env


def test_a_running_vm_is_synced_before_its_snapshot(tmp_path):
    cloud, calls, env = clone_dir(tmp_path, "RUNNING", True)
    proc = subprocess.run([str(cloud / "clone.sh"), "snapshot", "tb-job"], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    lines = calls.read_text().splitlines()
    sync = next(i for i, ln in enumerate(lines) if ln.startswith("ssh tb-job sync"))
    snap = next(i for i, ln in enumerate(lines) if "snapshots create" in ln)
    assert sync < snap


def test_no_snapshot_when_the_running_vm_cannot_be_synced(tmp_path):
    cloud, calls, env = clone_dir(tmp_path, "RUNNING", False)
    proc = subprocess.run([str(cloud / "clone.sh"), "snapshot", "tb-job"], env=env, capture_output=True, text=True)
    assert proc.returncode == 6 and "no snapshot taken" in proc.stderr
    assert "snapshots create" not in calls.read_text()


def test_a_stopped_vm_is_snapshotted_as_it_is(tmp_path):
    cloud, calls, env = clone_dir(tmp_path, "TERMINATED", False)
    proc = subprocess.run([str(cloud / "clone.sh"), "snapshot", "tb-job"], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    text = calls.read_text()
    assert "snapshots create" in text and "ssh " not in text


# the download cache on a clone

def cache(home: Path, blobs: dict) -> Path:
    """Same layout as the Hugging Face cache: snapshot files link to blobs, .no_exist holds empty markers."""
    root = home / ".cache/huggingface/hub/models--Org--Model"
    (root / "blobs").mkdir(parents=True)
    snap = root / "snapshots/abc123"
    snap.mkdir(parents=True)
    (root / ".no_exist/abc123").mkdir(parents=True)
    (root / ".no_exist/abc123/chat_template.jinja").write_text("")
    for name, text in blobs.items():
        blob = root / "blobs" / f"blob_{name}"
        blob.write_text(text)
        (snap / name).symlink_to(Path("../../blobs") / blob.name)
    return root


def run_check(home: Path) -> list[str]:
    env = dict(os.environ, HOME=str(home))
    env.pop("HF_HOME", None)
    env.pop("HF_HUB_CACHE", None)
    return subprocess.run(["bash", "-c", ps.empty_cache_files_command("Org/Model")], env=env, capture_output=True,
                          text=True).stdout.splitlines()


def test_a_zero_byte_file_in_the_cache_is_named(tmp_path):
    cache(tmp_path, {"config.json": "{}", "processor_config.json": "", "model.safetensors": "x" * 10})
    assert run_check(tmp_path) == ["EMPTY abc123/processor_config.json", "CHECKED"]


def test_a_whole_cache_and_a_cache_not_there_yet_pass(tmp_path):
    cache(tmp_path / "a", {"config.json": "{}", "processor_config.json": "{}"})
    assert run_check(tmp_path / "a") == ["CHECKED"]      # the markers under .no_exist do not count
    (tmp_path / "b").mkdir()
    assert run_check(tmp_path / "b") == ["CHECKED"]


class ListingVM:
    name = "tb-fake-w2"

    def __init__(self, out: str):
        self.out, self.calls = out, []

    def ssh(self, command, stdin=None, timeout=600):
        self.calls.append(command)
        return Done(self.out)


def test_a_clone_with_a_broken_cache_fails_before_its_server_starts():
    vm = ListingVM("EMPTY abc123/processor_config.json\nCHECKED\n")
    with pytest.raises(ps.BrokenModelCache) as err:
        ps.check_model_cache(vm, "Org/Model")
    assert "abc123/processor_config.json" in str(err.value) and "galaxy-tb-fake-w2" in str(err.value)
    ps.check_model_cache(ListingVM("CHECKED\n"), "Org/Model")
    with pytest.raises(ConnectionError):
        ps.check_model_cache(ListingVM(""), "Org/Model")


def test_a_part_whose_clone_fails_so_is_told_and_its_vm_let_go(tmp_path):
    """run_split drops the broken clone, names the file, and finishes the other part."""
    pytest.importorskip("dspy")
    from search import program_search

    class Workers:
        dropped, finished = [], []

        def drop(self, worker, why):
            self.dropped.append(worker)

        def part_done(self, worker):
            self.finished.append(worker)

    def run_part(worker, i):
        if worker == "w2":
            ps.check_model_cache(ListingVM("EMPTY abc/processor_config.json\nCHECKED\n"), "Org/Model")
        return {"state": "done"}

    events = tmp_path / "events.log"
    workers = Workers()
    out = program_search.run_split([(0, 5), (5, 10)], lambda i: None, lambda n: ["first", "w2"], run_part, workers,
                                   "job", "full test", events)
    assert [r["state"] for r in out] == ["done", "failed"]
    assert workers.dropped == ["w2"] and workers.finished == ["first"]
    text = events.read_text()
    assert "PART FAILED job part 2" in text and "processor_config.json" in text
