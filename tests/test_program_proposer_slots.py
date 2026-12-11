"""The limit on parallel proposer calls and the handling of usage limits (search/reflect.py)."""

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from search import reflect

REPO = Path(__file__).resolve().parent.parent

# stand-in proposer that logs its start and end
SLOW = """import json, os, sys, time
t0 = time.time(); time.sleep(0.6); t1 = time.time()
with open(os.environ["STUB_TIMES"], "a") as fh:
    fh.write(json.dumps([t0, t1]) + "\\n")
print("reply")
"""


@pytest.fixture
def env(tmp_path, monkeypatch):
    (tmp_path / "slow.py").write_text(SLOW)
    monkeypatch.setenv("PROPOSER_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setenv("PROPOSER_LOG", str(tmp_path / "log.jsonl"))
    monkeypatch.setenv("STUB_TIMES", str(tmp_path / "times.jsonl"))
    monkeypatch.setenv("PROPOSER_CMD", f"{sys.executable} {tmp_path / 'slow.py'}")
    monkeypatch.setenv("PROPOSER_MAX_PARALLEL", "2")
    monkeypatch.delenv("PROPOSER_CMD_IMAGES", raising=False)
    return tmp_path


def most_at_once(path: Path) -> int:
    spans = [json.loads(line) for line in path.read_text().splitlines()]
    events = sorted([(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans], key=lambda e: (e[0], e[1]))
    now = peak = 0
    for _, d in events:
        now += d
        peak = max(peak, now)
    return peak


def test_at_most_n_at_once_across_threads(env):
    infos = [{} for _ in range(6)]
    threads = [threading.Thread(target=reflect.run_proposer, args=("p",), kwargs={"retries": 0, "info": i})
               for i in infos]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most_at_once(env / "times.jsonl") == 2
    assert sorted(i["slot_wait_seconds"] > 0.3 for i in infos).count(True) >= 3   # four of six had to wait
    log = [json.loads(line) for line in (env / "log.jsonl").read_text().splitlines()]
    assert len(log) == 6 and {r["slot"] for r in log} <= {0, 1} and all("slot_wait_seconds" in r for r in log)
    assert not any(r["usage_limit"] for r in log)


def test_at_most_n_at_once_across_processes(env):
    code = "from search import reflect; reflect.run_proposer('p', retries=0)"
    procs = [subprocess.Popen([sys.executable, "-c", code], cwd=REPO) for _ in range(5)]
    assert [p.wait(timeout=120) for p in procs] == [0] * 5
    assert most_at_once(env / "times.jsonl") == 2


def test_a_usage_limit_is_told_apart(env, tmp_path, monkeypatch):
    (tmp_path / "limited.py").write_text("import sys\nsys.stderr.write('You have hit your usage limit. It resets at noon.')\n"
                                         "sys.exit(1)\n")
    (tmp_path / "broken.py").write_text("import sys\nsys.stderr.write('something else went wrong')\nsys.exit(2)\n")
    monkeypatch.setenv("PROPOSER_CMD", f"{sys.executable} {tmp_path / 'limited.py'}")
    info = {}
    with pytest.raises(reflect.ProposerUsageLimit):
        reflect.run_proposer("p", retries=0, info=info)
    assert info["usage_limit_attempts"] == 1
    monkeypatch.setenv("PROPOSER_CMD", f"{sys.executable} {tmp_path / 'broken.py'}")
    with pytest.raises(RuntimeError) as err:
        reflect.run_proposer("p", retries=0)
    assert not isinstance(err.value, reflect.ProposerUsageLimit)
    log = [json.loads(line) for line in (env / "log.jsonl").read_text().splitlines()]
    assert [r["usage_limit"] for r in log] == [True, False] and "usage limit" in log[0]["error"]


def test_the_gate_logs_waits_and_usage_limits(env, tmp_path, monkeypatch):
    from search.proposer_gate import Gate
    import urllib.request
    import urllib.error

    (tmp_path / "limited.py").write_text("import sys\nsys.stderr.write('429 Too Many Requests')\nsys.exit(1)\n")
    g = Gate(tmp_path / "images")
    try:
        token = g.open(tmp_path / "c", "")

        def call():
            body = json.dumps({"token": token, "messages": [{"role": "user", "parts": [{"type": "text", "text": "x"}]}]})
            req = urllib.request.Request(g.url + "/v1/propose", data=body.encode())
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return resp.status
            except urllib.error.HTTPError as exc:
                return exc.code

        monkeypatch.setattr("search.reflect.time.sleep", lambda s: None)   # no back-off between the two attempts
        assert call() == 200
        monkeypatch.setenv("PROPOSER_CMD", f"{sys.executable} {tmp_path / 'limited.py'}")
        assert call() == 503
        calls = [json.loads(line) for line in (tmp_path / "c" / "calls.jsonl").read_text().splitlines()
                 if json.loads(line)["event"] == "call"]
        assert [c["usage_limit"] for c in calls] == [False, True]
        assert all("slot_wait_seconds" in c for c in calls) and calls[1]["usage_limit_attempts"] == 2
    finally:
        g.shutdown()
