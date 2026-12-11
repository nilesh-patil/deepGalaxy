"""The proposer as a DSPy program (search/proposer_program.py). With its starting instructions it must ask what the
plain file search asks, byte for byte. The adapter and the engine are checked where DSPy is installed.
"""

import re

import pytest

from search import proposer_program as pp

JOBS = ("cnn-search", "tf-search")


@pytest.mark.parametrize("job", JOBS)
def test_starting_instructions_give_the_plain_request(job):
    arm = pp.ARM_OF[job]
    cs = pp.use_arm(arm)
    rows, folder = pp.records(job)
    for g in sorted({r["generation"] for r in rows}):
        before = [r for r in rows if r["generation"] < g]
        given_names = [r["given_file"] for r in rows if r["generation"] == g and r.get("given_file")]
        given = [(n, (pp.REPO / n).read_text()) for n in given_names]
        for k, left in ((1, 20 - len(before) - 1), (4, max(0, 16 - len(before))), (2, 0)):
            plain = cs.prompt_for(k, before, folder, left, given)
            ours = pp.render(cs.ASK, pp.state_inputs(k, before, folder, left, given, arm))
            assert ours == plain, (job, g, k)


@pytest.mark.parametrize("job", JOBS)
def test_states_one_per_generation_without_test_numbers(job):
    rows, _ = pp.records(job)
    found = pp.states(job)
    assert [s["generation"] for s in found] == sorted({r["generation"] for r in rows})
    for s in found:
        assert s["inputs"]["files_wanted"] == 1
        text = pp.render(pp.texts(pp.ARM_OF[job])["ask"], s["inputs"])
        assert "Write exactly 1 new training files" in text or "Write exactly 1 new" in text
        # Only the table is searched, because the background names the test splits in its rules. An idea may say "at
        # test time".
        assert not re.search(r"test[ _-]?(rmse|subset|split|score|set)", s["inputs"]["candidate_table"], re.I)


def test_placeholders_filled_and_numbers_kept_without_them():
    text = pp.fill("Write {k} files; {left} left; trial {trial} s with {trial_val} images.", 3, 7)
    assert "{" not in text and "Write 3 files; 7 left" in text and "Files wanted" not in text
    lost = pp.fill("Write good files.", 3, 7)
    assert lost.endswith("Files wanted in this reply: 3. Candidates left after these: 7.\n")


def test_program_adapter_and_bare_request(monkeypatch):
    pytest.importorskip("dspy")
    from search import reflect

    _, adapter_cls, program_cls = pp.program_classes()
    cs = pp.use_arm("ladder")
    state = pp.states("cnn-search")[4]
    sent = []
    monkeypatch.setattr(reflect, "run_proposer", lambda prompt, timeout=600, retries=5, info=None: sent.append(prompt) or "### Candidate 1: x\n```python\nIDEA = 'x'\n```")
    import dspy

    prog = program_cls(cs.ASK)
    with dspy.context(lm=pp.program_lm()):
        reply = prog(**state["inputs"]).reply
    assert sent == [pp.render(cs.ASK, state["inputs"])]
    assert reply.startswith("### Candidate 1")


def test_gate_held(tmp_path, monkeypatch):
    from search import code_search

    status = tmp_path / "status.txt"
    monkeypatch.delenv("GALAXY_GATE_FILE", raising=False)
    assert not code_search.gate_held()
    monkeypatch.setenv("GALAXY_GATE_FILE", str(status))
    assert not code_search.gate_held()          # no file: open
    status.write_text("QUESTION 7 (answered)\n")
    assert not code_search.gate_held()
    status.write_text("QUESTION (automatic): projection past the ask line\n")
    assert code_search.gate_held()


def test_error_text_to_the_proposer_holds_no_names(monkeypatch):
    """Failure text goes through for_proposer, which replaces the home path and VM names and drops the project id."""
    from pathlib import Path

    from search import code_search, scrub_names

    monkeypatch.setattr(scrub_names, "_PROJECT", ["acme-proj-123"])
    home = str(Path.home())
    err = (f'Traceback: File "{home}/galaxy/cnn/harness.py", line 3; ssh: gcloud compute ssh galaxy-cnn-search-dspy-w2 '
           "--project=acme-proj-123 --zone=asia-x1-a failed on galaxy-cs-trial-tf; project acme-proj-123")
    out = scrub_names.for_proposer(err)
    assert home not in out and Path.home().name not in out and "acme-proj-123" not in out and "galaxy-" not in out
    assert "~/galaxy/cnn/harness.py" in out and "the VM" in out and "line 3" in out
    row = {"round": 4, "generation": 2, "candidate": "abc", "state": "failed", "error": err, "idea": "x", "family": "f"}
    line = code_search.summary_line(row)
    assert "acme-proj-123" not in line and home not in line and "galaxy-cnn-search" not in line
