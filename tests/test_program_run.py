"""search/program_run.py on single candidates, with short limits and the synthetic endpoint.

Needs DSPy, skipped without it.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("dspy")

from search import program_synthetic as syn  # noqa: E402
from search.program_run import candidate_hash  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SIZES = {"n_pool": 30, "n_val": 120, "n_test_subset": 10, "n_test_extra": 5}
VAL_N = 100


@pytest.fixture(scope="module")
def endpoint():
    ep = syn.FakeEndpoint(syn.SyntheticData(**SIZES), unparsed_share=0.1)
    yield ep
    ep.close()


def env():
    e = dict(os.environ, PYTHONPATH=str(REPO))
    for k in ("PROPOSER_CMD", "PROPOSER_CMD_IMAGES"):
        e.pop(k, None)
    return e


def program_run(endpoint, tmp: Path, text: str | None, *extra, name="run"):
    out = tmp / name
    args = [sys.executable, "-m", "search.program_run", "--out", str(out), "--api-base", endpoint.url,
            "--served-name", endpoint.name, "--synthetic", json.dumps(SIZES), "--val-n", str(VAL_N),
            "--trial-seconds", "3", "--optimise-seconds", "3", "--score-seconds", "20"]
    if text is not None:
        (tmp / f"{name}.py").write_text(text)
        prompt = tmp / "prompt.txt"
        prompt.write_text(syn.SYNTHETIC_PROMPT)
        args += ["--candidate", str(tmp / f"{name}.py"), "--prompt-file", str(prompt)]
    proc = subprocess.run(args + list(extra), cwd=REPO, env=env(), capture_output=True, text=True, timeout=600)
    rec = json.loads((out / "record.json").read_text()) if (out / "record.json").exists() else None
    return proc, rec, out


def test_the_optimisation_step_is_stopped_at_its_limit_and_the_last_handover_scored(endpoint, tmp_path):
    proc, rec, out = program_run(endpoint, tmp_path, syn.FOREVER, "--optimise-seconds", "2")
    assert rec["state"] == "done", rec.get("error")
    opt = rec["optimise"]
    assert opt["stopped_at_limit"] and 2.0 <= opt["seconds"] < 4.0 and opt["handovers"] >= 2
    assert opt["program_scored"].startswith("the last program handed over")
    assert "BETTER" in (out / "program.json").read_text()          # the handed-over program was scored
    _, plain, _ = program_run(endpoint, tmp_path, syn.single("better"), name="better")
    assert rec["val"]["rmse"] == plain["val"]["rmse"]
    assert rec["trial"]["optimise_stopped_at_limit"] is True


def test_a_step_that_hands_over_nothing_leaves_the_program_as_written(endpoint, tmp_path):
    text = syn.FOREVER.replace('''    program.predict.signature = program.predict.signature.with_instructions("Estimate the ten questions. BETTER")
    api.handover(program)
''', "").replace("        api.handover(program)\n", "")
    proc, rec, out = program_run(endpoint, tmp_path, text, "--optimise-seconds", "1.5")
    assert rec["state"] == "done", rec.get("error")
    assert rec["optimise"]["stopped_at_limit"] and rec["optimise"]["handovers"] == 0
    assert rec["optimise"]["program_scored"].startswith("the program as written")
    assert "BETTER" not in (out / "program.json").read_text()


def test_too_slow_to_score(endpoint, tmp_path):
    proc, rec, _ = program_run(endpoint, tmp_path, syn.SLOW, "--score-seconds", "1.5")
    assert rec["state"] == "failed" and rec["failure"] == "too slow to score"
    assert "val" not in rec and 1.5 <= rec["seconds"]["score"] < 3.5


def test_failures_keep_their_reason(endpoint, tmp_path):
    _, rec, _ = program_run(endpoint, tmp_path, syn.TRIAL_CRASH, name="trial")
    assert rec["state"] == "failed" and rec["failure"] == "trial" and "got 29" in rec["error"]
    _, rec, _ = program_run(endpoint, tmp_path, syn.CRASH_IN_RUN, name="crash")
    assert rec["failure"] == "crashed in the optimisation step" and "larger than this step" in rec["error"]
    _, rec, _ = program_run(endpoint, tmp_path, syn.NUMPY_FIRST, name="check")
    assert rec["failure"] == "source check" and "imports numpy" in rec["error"]


def test_records_of_a_scored_run(endpoint, tmp_path):
    _, rec, out = program_run(endpoint, tmp_path, syn.SAMPLES)
    assert rec["state"] == "done"
    assert rec["model_calls"]["score"] == 3 * VAL_N and rec["sample_seeds"]["score"] == [0, 1, 2]
    assert rec["val"]["n_galaxies"] == VAL_N and rec["val_unparsed"] == rec["val"]["n_missing"] > 0
    assert rec["val_constant_rmse"] == rec["val_checks"]["rmse_constant"]
    assert rec["ids_read"]["val"]["distinct_ids"] == VAL_N and rec["ids_read"]["val"]["in_official_test_split"] == 0
    assert rec["ids_read"]["program_pool"]["in_validation_pool"] == 0
    assert set(rec["seconds"]) == {"trial", "optimise", "score"} and rec["optimise"]["ran"] is False
    for name in ("candidate.py", "program.json", "stored_prompt.txt", "val_predictions.jsonl"):
        assert (out / name).exists()


def test_a_saved_program_is_scored_again_with_no_proposer(endpoint, tmp_path):
    _, rec, out = program_run(endpoint, tmp_path, syn.FEWSHOT)
    assert rec["state"] == "done" and "program_pool:" in (out / "program.json").read_text()
    proc, again, _ = program_run(endpoint, tmp_path, None, "--score-saved", str(out), "--split", "val", "--n", str(VAL_N),
                                 name="again")
    assert again["state"] == "done", proc.stdout + proc.stderr
    assert again["result"]["rmse"] == rec["val"]["rmse"]
    first = [json.loads(line) for line in (out / "val_predictions.jsonl").read_text().splitlines()]
    second = [json.loads(line) for line in (tmp_path / "again" / "predictions.jsonl").read_text().splitlines()]
    assert first == second


def test_a_test_split_needs_a_winner_that_passed_its_reading(endpoint, tmp_path):
    _, rec, out = program_run(endpoint, tmp_path, syn.single("better"))
    check = tmp_path / "winner_check.json"
    for content in (None, {"passed": False}, {"passed": True, "candidate": "000000000000"}):
        extra = []
        if content is not None:
            check.write_text(json.dumps(content))
            extra = ["--winner-check", str(check)]
        proc, _, test_out = program_run(endpoint, tmp_path, None, "--score-saved", str(out), "--split", "test_subset",
                                        *extra, name="test")
        assert proc.returncode != 0 and "refused" in proc.stderr
        assert not (test_out / "record.json").exists() and not (test_out / "ids_read").exists()
    check.write_text(json.dumps({"passed": True, "candidate": candidate_hash((out / "candidate.py").read_text())}))
    proc, rec, _ = program_run(endpoint, tmp_path, None, "--score-saved", str(out), "--split", "test_subset",
                               "--winner-check", str(check), name="test")
    assert rec["state"] == "done" and rec["result"]["n_galaxies"] == SIZES["n_test_subset"]
    assert rec["ids_read"]["test_subset"]["in_test_subset"] == SIZES["n_test_subset"]
