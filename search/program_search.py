"""Search over DSPy programs for one model, in generations of candidate files (variant A of
``results/protocol_dspy_autoresearch.md``).

    python -m search.program_search --job qwen35-08b                      # on the driver, the job's VMs as workers
    python -m search.program_search --job qwen35-08b --score-winner test_subset --winner-check <winner_check.json>
    python -m search.program_search --job synthetic --synthetic --workers 4 --optimise-seconds 4 --score-seconds 6

A candidate is a Python file with a DSPy program and optionally an optimisation step (``search/program_api.py``). There
are 20 per model in 5 generations. The first is given, the others come from the proposer, which sees all earlier files
and results. After a source check and a short trial (two repairs each) the optimisation step gets 20 minutes, and the
program is scored on the 300 validation galaxies. The lowest RMSE wins.

Candidate code runs on the VMs (``search/program_run.py``), never on the driver, which holds the sign-ins. It reaches
the proposer through ``search/proposer_gate.py`` over a reverse ssh tunnel. ``--synthetic`` uses local stand-ins for
VMs, endpoint and proposer (``search/program_synthetic.py``).

Everything goes to ``runs/<job>/program_search/``: ``candidates.jsonl``, all versions of the files in ``candidates/``,
``generation_<g>/``, ``round_<n>/``, ``winner/`` and ``summary.json``. An interrupted search resumes from there.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.metadata
import inspect
import json
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from base64 import b64decode
from contextlib import contextmanager, nullcontext
from pathlib import Path

from . import program_api
from .serve_wait import SERVE_DEADLINE_SECONDS, check_model_cache, serve_launch, wait_for_server  # noqa: F401
from .program_check import check_source, declared
from .program_run import LIMITS, TEST_SPLITS, candidate_hash, model_of
from .reflect import GIVEN, generation_setting, run_proposer

REPO = Path(__file__).resolve().parent.parent
ROUNDS, GENERATION_SIZE, REPAIRS = 20, 4, 2
VM_ENDPOINT_PORT = 8000   # the model's endpoint, on the VM's loopback
VM_GATE_PORT = 8790       # the proposer gate on a VM, through the reverse tunnel
# the files copied back from a run, at most FETCH_BYTES each, no links
FETCH = ("record.json", "program.json", "val_predictions.jsonl", "predictions.jsonl", "calls.jsonl", "partial.json",
         "log.txt", "log_trial.txt", "log_optimise.txt", "log_score.txt", "stored_prompt.txt", "candidate.py",
         "saved_program.json")
FETCH_BYTES = 16_000_000
READ_TRIES, READ_WAIT = 3, 20   # tries of a fetch from a VM, seconds between them
SPLIT_SIZES = {"val": 2000, "test_subset": 2000, "test": 18797}   # "val" is the whole validation pool
GIVEN_FILE = "search/programs/given_stage_d.py"
EXAMPLE_FILE = "search/programs/tree_fewshot.py"

OBJECTIVE = """\
Find the DSPy program that gets the most out of one small vision-language model, as shipped (no training), at
predicting Galaxy Zoo 2 vote fractions from galaxy images: write candidate program files whose predictions reach
the lowest RMSE on 300 validation galaxies. Lower is better."""

BACKGROUND = """\
THE TASK
SDSS galaxy images (424x424 RGB). Volunteers answered up to ten questions per galaxy, 30 answers in all; the
target is the fraction of volunteers choosing each answer (per question the fractions sum to 1). A question is
asked only when an earlier answer leads to it (a decision tree: api.FOLLOW_UP), so for many galaxies some
questions have no votes and are not scored. The score is the RMSE over every (galaxy, answer) cell that has a
target, on 300 validation galaxies: a place without a value counts as 1/k (k answers of its question); values
are clipped to [0, 1]; nothing is renormalised. Predicting the mean vote fraction of each answer scores about
0.279 there. Next to every score two checks are shown: how many of the 9,000 values had no value, and the
constant-answer score (the same predictions with each answer replaced by its mean over the 300). A program
whose RMSE is within 0.002 of its constant-answer score says nothing about the individual galaxy.

THE MODEL
{model}, served by the harness behind a chat-completions endpoint: greedy decoding unless a call asks for
sampled replies (with seeds the harness sets and records), at most 512 new tokens per call. Requests with
several images (examples placed before the question) are taken where the model's processor takes them; where
it does not, such a request is refused (a short trial shows it). The single call of the earlier DSPy prompt
stage (the given first candidate, below) is the starting point.

THE BUDGET
A file first gets a short trial: its optimisation step for at most {trial} s on {trial_n} program-pool galaxies,
then its program on those galaxies. Then its optimisation step gets {optimise} s of wall clock from its start
(the model is loaded already); at the limit it is stopped and the last program it handed over is the candidate
(the program as written if it handed over none). Then the program is scored on the 300 in at most {score} s:
the endpoint batches up to 16 requests in flight, so a program of one call per galaxy takes a few minutes on the
larger models and one of ten calls per galaxy ten times that. Longer is a failed candidate with no score. A
crash in the optimisation step or while scoring is a failed candidate too.

THE RULES (a file that breaks them is refused or disqualified)
A candidate may change how the model is asked and how its replies are read: one call per question instead of
30 numbers at once; walking the question tree; examples (a pool galaxy with its vote fractions written out)
placed in the request, chosen by a DSPy optimiser; instructions written or rewritten by a DSPy optimiser (GEPA,
MIPROv2, bootstrapped few-shot); reading the probabilities of answer tokens instead of written percentages;
several sampled replies averaged; a different parser. Its optimisation step may use only the program pool
(api.pool(): 2,000 training galaxies with images and labels); it has no other access to the data.
Arithmetic on the model's outputs is limited to: turning percentages into fractions; the expected value over
the probabilities of answer tokens; the plain mean of repeated replies or calls; dividing a question's values
by their sum; clipping to [0, 1]; combining a parent question with its follow-ups only where that is needed to
state what was asked (no reweighting).
A candidate may not change weights (no training, no adapter, no gradient step); may not fit or carry numbers of
its own (no fitted readout, no calibration, no table of typical values, no constant blended into an answer, no
fallback number for an unparsed answer: a place without a value stays without one); may not read anything but
what it is handed. The only things learned are instruction text and the choice of examples.
The source check refuses, without running it, a file that imports anything but dspy, search.program_api and
the standard-library modules {stdlib}; calls a fitting function; holds a literal list, tuple or dict of more
than five numbers; opens files or the dataset; makes a language model of its own; names the validation or test
splits or their files (or uses a string that is a split's name); or uses private parts (names with a leading
underscore, other than its own self._x) of what it is handed. The winner's file is also read against the
arithmetic rule by hand before it is scored on anything else; a winner that breaks a rule is disqualified.

THE INTERFACE (search/program_api.py; `from search import program_api as api`)
{interface}

THE GIVEN FIRST CANDIDATE ({given})
```python
{given_text}```

AN EXAMPLE FILE ({example}), to show the interface (one call per question walking the tree, bootstrapped
few-shot examples per question)
```python
{example_text}```"""

ASK = """\
This is generation {g} of {generations}. Write exactly {k} new program files. They run at the same time and none
of them sees the others' results, so spend them on {k} different directions (how the model is asked, how many
calls, which optimiser, how replies are read), not on small variations of one idea. {left} more candidates can be
tried after these, in later generations that will see these results.

Each file must be complete and stand on its own, and must pass the source check and the short trial; a file
that fails either can be repaired at most twice. Reply with {k} sections and nothing else, each of the form

### Candidate <n>: <one line: what this file tries and why>
Based on: <the id of the candidate above whose file you started from, or "new">
```python
<the complete file>
```
"""

REPAIR = """\
The file below {what}. Return the corrected complete file in one ```python block and nothing else. Keep the idea;
change only what is needed.

What went wrong:
{error}

The file:
```python
{source}
```
"""


def interface_text() -> str:
    """The interface part of the proposer's request. It is built from the docstrings of ``program_api``, which are
    therefore prompt text."""
    parts = [inspect.getdoc(program_api).split("The names of ``__all__``")[0].strip(), "",
             "Names (the whole interface; any other api.<name> is refused):"]
    for name in sorted(program_api.__all__):
        obj = getattr(program_api, name)
        if inspect.isclass(obj) or inspect.isfunction(obj):
            sig = "" if inspect.isclass(obj) else str(inspect.signature(obj))
            doc = (inspect.getdoc(obj) or "").split("\n\n")[0].replace("\n", " ")
            parts.append(f"  api.{name}{sig}: {doc}")
        elif isinstance(obj, (str, int, float, tuple, dict)) or obj is None:
            text = repr(obj)
            parts.append(f"  api.{name} = {text if len(text) < 160 else text[:160] + ' ...'}")
    return "\n".join(parts)


def winner_of(rows: list[dict]) -> dict | None:
    done = [r for r in rows if r["state"] == "done"]
    return min(done, key=lambda r: (r["val_rmse"], r["round"])) if done else None


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


from .scrub_names import for_proposer  # noqa: E402  (the one set of name helpers)


def summary_block(r: dict, out: Path) -> str:
    head = f"Candidate {r['candidate']} (round {r['round']}, generation {r['generation']}): {r.get('idea') or '(no idea line)'}"
    if r["state"] == "done":
        result = (f"validation RMSE {r['val_rmse']:.4f}; values without a parsed answer {r.get('val_unparsed')} of "
                  f"{30 * (r.get('val_n') or 300)}; constant-answer RMSE {r.get('val_constant_rmse'):.4f}"
                  + ("; collapsed to a constant" if r.get("val_collapsed") else "")
                  + f"; model calls while scoring {(r.get('model_calls') or {}).get('score')}, scoring took "
                  f"{(r.get('seconds') or {}).get('score')} s; optimisation step {(r.get('seconds') or {}).get('optimise')} s, "
                  f"{(r.get('optimise') or {}).get('program_scored', '')}")
    else:
        result = f"FAILED ({r.get('failure')}): " + (r.get("error") or "")[-600:].replace("\n", " ")
    text = (out / r["source_file"]).read_text() if r.get("source_file") and (out / r["source_file"]).exists() else ""
    return for_proposer(head + "\n-> " + result + ("\n```python\n" + text + "```" if text else ""))


def prompt_for(k: int, rows: list[dict], out: Path, generation: int, generations: int, left: int, model: str,
               given: list[str]) -> str:
    stdlib = ", ".join(sorted(__import__("search.program_check", fromlist=["STDLIB"]).STDLIB))
    parts = [OBJECTIVE, BACKGROUND.format(
        model=model, trial=int(LIMITS["trial_seconds"]), trial_n=LIMITS["trial_n"],
        optimise=int(LIMITS["optimise_seconds"]), score=int(LIMITS["score_seconds"]), stdlib=stdlib,
        interface=interface_text(), given=GIVEN_FILE, given_text=(REPO / GIVEN_FILE).read_text(), example=EXAMPLE_FILE,
        example_text=(REPO / EXAMPLE_FILE).read_text())]
    if rows:
        parts.append("Every candidate so far, with its file:\n\n" + "\n\n".join(summary_block(r, out) for r in rows))
    for name in given:
        parts.append(f"A file that runs in this same generation, as given (you do not have its result yet): {name}")
    parts.append(ASK.format(g=generation, generations=generations, k=k, left=left))
    return "\n\n".join(parts)


def parse_reply(reply: str) -> list[tuple[str, str, str]]:
    found = re.findall(r"###\s*Candidate\s*\d+\s*:\s*([^\n]*)\n+(?:Based on:\s*([^\n]*)\n+)?```(?:python|py)?\n(.*?)\n```",
                       reply, flags=re.S)
    return [(text.rstrip() + "\n", reason.strip(), (base or "new").strip().strip('"`')) for reason, base, text in found]


SECOND_READING = "second reading of the reply (text stood between the heading and the file)"


def parse_reply_tolerant(reply: str) -> list[tuple[str, str, str]]:
    """Like ``parse_reply``, with any text allowed between a "### Candidate n" heading and its python block."""
    heads = list(re.finditer(r"###\s*Candidate\s*\d+\s*:\s*([^\n]*)\n", reply))
    out = []
    for i, h in enumerate(heads):
        body = reply[h.end():heads[i + 1].start() if i + 1 < len(heads) else len(reply)]
        fence = re.search(r"```(?:python|py)?\n(.*?)\n```", body, flags=re.S)
        if not fence:
            continue
        based = re.search(r"^\s*Based on:\s*([^\n]*)$", body[:fence.start()], flags=re.M)
        out.append((fence.group(1).rstrip() + "\n", h.group(1).strip(),
                    (based.group(1) if based else "new").strip().strip('"`')))
    return out


def fill_from_saved_replies(cands: list, k: int, tried: set, gen_dir: Path) -> None:
    """Fill empty places with files that ``parse_reply_tolerant`` finds in the saved replies. ``read_by.json`` notes
    which ones."""
    extra = {}
    for n in (1, 2):
        path = gen_dir / f"reply_{n}.txt"
        if len(cands) >= k or not path.exists():
            continue
        for text, reason, base in parse_reply_tolerant(path.read_text()):
            if len(cands) >= k:
                break
            if candidate_hash(text) in tried:
                continue
            tried.add(candidate_hash(text))
            cands.append((text, reason, base))
            extra[candidate_hash(text)] = {"read_by": SECOND_READING, "read_from": path.name}
    if extra:
        (gen_dir / "read_by.json").write_text(json.dumps(extra, indent=1) + "\n")


# Generations whose files the strict reader had dropped, run again (results/protocol_dspy_autoresearch.md, Revision 4).
LATE = "the reader had dropped this generation's files; run after the search was reopened"
LOST = "_lost_to_reader"            # suffix of the folders of such a generation and its rounds
REOPEN_WORK = "candidates_reopened.jsonl"   # rows of the reopened search until it is complete
REOPEN = {   # (job, variant): the lost generations and the first saved reply, whose files are run
    ("gemma4-e2b", "A"): {"generations": [4],
                          "reply_sha256": "5eae316f2c4975f3cc8035e75ab34becde751b7bbb6d161568ac18fde86520d4",
                          "ids": ["21c1cf2a40c9", "929dc328f710", "48a1c2d8055b", "de453c2e3863"]},
    ("qwen35-4b", "B"): {"generations": [4, 5], "mark_running": True,
                         "reply_sha256": "4b9fb6eb165ba77ff73ec8bff66a6c8af549c9a586b2a7f8d9f62655f3bc23ca",
                         "ids": ["b18a7002c4f4", "5850629ad2c1", "41045d19acc4", "7e74b0e92f31"]},
}


def _lines(path: Path) -> list[str]:
    return [line if line.endswith("\n") else line + "\n"
            for line in path.read_text().splitlines(keepends=True) if line.strip()] if path.exists() else []


def reopen_prepare(out: Path, spec: dict) -> dict:
    """Prepare a search for running its lost generations again.

    The first one takes the files of its saved reply, checked against ``spec``, and later ones are proposed anew. The
    old folders get the suffix ``_lost_to_reader``. New rows go to ``candidates_reopened.jsonl`` until
    ``reopen_assemble`` merges them. A second call returns the stored ``reopened.json``.
    """
    record_path = out / "reopened.json"
    if record_path.exists():
        rec = json.loads(record_path.read_text())
        if rec.get("state") == "done":
            raise SystemExit(f"refused: {out} was reopened and completed already (reopened.json)")
        return rec
    lost = sorted(spec["generations"])
    rows = [json.loads(line) for line in _lines(out / "candidates.jsonl")]
    lost_rows = [r for r in rows if r["generation"] in lost]
    wrong = [r["round"] for r in lost_rows if r.get("state") != "failed" or r.get("failure") != "no file from the proposer"]
    if not lost_rows or wrong:
        raise SystemExit(f"refused: the rows of generations {lost} are not all places left without a file ({wrong})")
    first_round = min(r["round"] for r in lost_rows)
    reply = out / f"generation_{lost[0]:02d}" / "reply_1.txt"
    raw = reply.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != spec["reply_sha256"]:
        raise SystemExit(f"refused: {reply} has sha256 {sha}, not {spec['reply_sha256']}; nothing changed")
    files = parse_reply_tolerant(raw.decode())
    ids = [candidate_hash(text) for text, _, _ in files]
    if ids != spec["ids"]:
        raise SystemExit(f"refused: the files of {reply} have the ids {ids}, not {spec['ids']}; nothing changed")
    for g in lost:
        if (out / f"generation_{g:02d}{LOST}").exists():
            raise SystemExit(f"refused: generation_{g:02d}{LOST} exists already")
    for g in lost:
        if (out / f"generation_{g:02d}").exists():
            (out / f"generation_{g:02d}").rename(out / f"generation_{g:02d}{LOST}")
    for r in lost_rows:
        if (out / f"round_{r['round']:02d}").exists():
            (out / f"round_{r['round']:02d}").rename(out / f"round_{r['round']:02d}{LOST}")
    for g in lost[1:]:
        if (out / f"generation_{g:02d}{LOST}").exists():
            (out / f"generation_{g:02d}{LOST}" / "note.txt").write_text(
                f"not run: written against a history in which generation {lost[0]} had failed\n")
    old = out / f"generation_{lost[0]:02d}{LOST}"
    new = out / f"generation_{lost[0]:02d}"
    new.mkdir()
    if (old / "proposer_setting.txt").exists():
        shutil.copyfile(old / "proposer_setting.txt", new / "proposer_setting.txt")
    (new / "read_by.json").write_text(json.dumps(
        {i: {"read_by": SECOND_READING, "read_from": f"{old.name}/reply_1.txt"} for i in ids}, indent=1) + "\n")
    (new / "candidates.json").write_text(json.dumps(files, indent=1))   # the loop takes these as already proposed
    for g in lost:
        (out / f"generation_{g:02d}").mkdir(exist_ok=True)
        (out / f"generation_{g:02d}" / "row_fields.json").write_text(json.dumps({"ran_late": LATE}) + "\n")
    gens = _lines(out / "generations.jsonl")
    (out / "generations_lost_to_reader.jsonl").write_text("".join(g for g in gens if json.loads(g)["generation"] in lost))
    (out / "generations.jsonl").write_text("".join(g for g in gens if json.loads(g)["generation"] not in lost))
    (out / REOPEN_WORK).write_text("".join(line for line, r in zip(_lines(out / "candidates.jsonl"), rows)
                                           if r["round"] < first_round))
    winner = winner_of(rows)
    rec = {"generations": lost, "rounds": [r["round"] for r in lost_rows],
           "reply": f"{old.name}/reply_1.txt", "reply_sha256": sha, "files": ids,
           "read_with": "the tolerant reading (text allowed between a heading and its file), files in the order written",
           "later_rows_kept": [r["round"] for r in rows if r["round"] > max(r_["round"] for r_ in lost_rows)],
           "winner_before": {k: winner.get(k) for k in ("round", "candidate", "val_rmse")} if winner else None,
           "state": "running"}
    (out / "reopen_clock.json").write_text(json.dumps({"started": time.time()}) + "\n")   # not exported
    if spec.get("mark_running") and (out / "summary.json").exists():
        summary = json.loads((out / "summary.json").read_text())
        summary.update(complete=False, reopened=True, reopen_state="running")
        (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    record_path.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def reopen_assemble(out: Path, rec: dict) -> list[dict]:
    """Merge the reopened rows into ``candidates.jsonl`` and return all rows. The other lines stay as they are, except
    for a ``note`` on the later ones. The lost rows go to ``rounds_lost_to_reader.jsonl``."""
    lines = _lines(out / "candidates.jsonl")
    rows = [json.loads(line) for line in lines]
    lost, first = set(rec["rounds"]), min(rec["rounds"])
    before = [line for line, r in zip(lines, rows) if r["round"] < first]
    work = _lines(out / REOPEN_WORK)
    if work[:len(before)] != before:
        raise SystemExit("refused: the rows before the reopened rounds differ from candidates.jsonl")
    note = f"proposed without the results of rounds {min(lost)}-{max(lost)}"
    later = []
    for line, r in zip(lines, rows):
        if r["round"] > max(lost):
            if "note" in r:
                raise SystemExit(f"refused: round {r['round']} has a note already")
            body = line.rstrip("\n")
            later.append(body[:-1] + ", " + json.dumps("note") + ": " + json.dumps(note) + "}\n")
    new_lines = before + work[len(before):] + later
    new_rows = [json.loads(line) for line in new_lines]
    if [r["round"] for r in new_rows] != list(range(1, len(new_rows) + 1)):
        raise SystemExit(f"refused: the rounds would read {[r['round'] for r in new_rows]}")
    (out / "rounds_lost_to_reader.jsonl").write_text("".join(line for line, r in zip(lines, rows) if r["round"] in lost))
    notes_path = out / "notes_on_rounds.json"
    if notes_path.exists():
        notes = json.loads(notes_path.read_text())
        moved = {k: v for k, v in notes.items() if int(k) in lost}
        if moved:
            (out / "notes_on_rounds_lost_to_reader.json").write_text(json.dumps(moved, indent=1) + "\n")
            notes_path.write_text(json.dumps({k: v for k, v in notes.items() if int(k) not in lost}, indent=1) + "\n")
    gens = _lines(out / "generations.jsonl")
    (out / "generations.jsonl").write_text("".join(sorted(gens, key=lambda g: json.loads(g)["generation"])))
    tmp = out / "candidates.jsonl.reopened_tmp"
    tmp.write_text("".join(new_lines))
    os.replace(tmp, out / "candidates.jsonl")
    return new_rows


# where the candidates run
class StandIn:
    """A local subprocess in place of a GPU VM, for the synthetic mode."""

    def __init__(self, name: str, root: Path, endpoint):
        self.name, self.root, self._endpoint = name, Path(root), endpoint
        self.root.mkdir(parents=True, exist_ok=True)
        self.api_base, self.served = endpoint.url, endpoint.name

    def fresh(self, rel: str) -> None:
        path = self.root / rel
        if path.exists():
            n = 1
            while Path(f"{path}_interrupted_{n}").exists():
                n += 1
            path.rename(f"{path}_interrupted_{n}")
        path.mkdir(parents=True)

    def put(self, rel: str, data: bytes) -> None:
        (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
        (self.root / rel).write_bytes(data)

    def run(self, args: list[str], env: dict, rel_log: str, timeout: float) -> None:
        clean = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.root), "LANG": "C.UTF-8",
                 "PYTHONPATH": str(REPO), **env}
        (self.root / rel_log).parent.mkdir(parents=True, exist_ok=True)
        with open(self.root / rel_log, "w") as log:
            try:
                subprocess.run([sys.executable, "-m", "search.program_run", *args], cwd=self.root, env=clean,
                               stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            except subprocess.TimeoutExpired:
                raise ConnectionError("no answer from the machine within its limit")

    def run_detached(self, args: list[str], env: dict, rel_log: str, timeout: float, poll: float = 60) -> None:
        self.run(args, env, rel_log, timeout)

    def read(self, rel: str, names) -> dict:
        out = {}
        for name in names:
            path = self.root / rel / name
            if path.is_file() and not path.is_symlink():
                with open(path, "rb") as fh:
                    out[name] = fh.read(FETCH_BYTES)
        return out

    @contextmanager
    def gate_route(self, gate):
        yield gate.url

    def close(self):
        self._endpoint.close()


class VM:
    """A GPU VM of the pool (``galaxy-ps-<job>``, ``-w2`` ...) that serves the model on its loopback."""

    def __init__(self, job: str, pool_job: str, model: str, name: str, log):
        self.job, self.pool_job, self.model, self.name, self._log = job, pool_job, model, name, log
        self.served = f"{model}@base"
        self.api_base = f"http://127.0.0.1:{VM_ENDPOINT_PORT}/v1"
        self._ready = False
        self._lock = threading.Lock()

    def ssh(self, command: str, stdin: bytes | None = None, timeout: float | None = 600):
        try:
            return subprocess.run([str(REPO / "cloud" / "ssh.sh"), self.name, command], input=stdin,
                                  capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ConnectionError(f"no answer from galaxy-{self.name}")

    def _endpoint_up(self) -> bool:
        up = self.ssh(f"curl -s -o /dev/null -w '%{{http_code}}' http://127.0.0.1:{VM_ENDPOINT_PORT}/v1/models")
        return b"200" in up.stdout

    def prepare(self) -> None:
        """Once per VM: code, environments, dataset and endpoint. The timings go to ``machines.jsonl``."""
        from vlm.models import MODELS

        from . import remote

        with self._lock:
            if self._ready:
                return
            times, t0 = {}, time.time()
            proc = subprocess.run([str(REPO / "cloud" / "push.sh"), self.name], capture_output=True, timeout=1800)
            if proc.returncode != 0:
                raise ConnectionError(f"could not send the code to galaxy-{self.name}: {proc.stderr[-300:]!r}")
            times["push_seconds"] = round(time.time() - t0, 1)
            t0 = time.time()
            run_setup(self, remote.setup_command(self.pool_job, "vlm search"))
            times["setup_seconds"] = round(time.time() - t0, 1)
            for rel in (f"results/jobs/{self.job}/job.json", f"results/jobs/{self.job}/prompts/d.txt"):
                if (REPO / rel).exists():
                    self.put(rel, (REPO / rel).read_bytes())
            t0 = time.time()
            started, pid_rel = False, None
            log_rel = f"runs/{self.pool_job}/serve.log"
            if not self._endpoint_up():
                started, pid_rel = True, f"runs/{self.pool_job}/serve.pid"
                max_batch = 8 if MODELS[self.model].params_b >= 3 else 16
                check_model_cache(self, MODELS[self.model].repo)
                self.ssh(serve_launch(remote.python(self.pool_job, f"-m vlm.serve --model {self.model} "
                                                                   f"--name '{self.served}' --port {VM_ENDPOINT_PORT} "
                                                                   f"--max-batch {max_batch}"), log_rel, pid_rel))
            wait_for_server(self, VM_ENDPOINT_PORT, log_rel, pid_rel)
            times["model_load_seconds" if started else "endpoint_found_seconds"] = round(time.time() - t0, 1)
            gpu = self.ssh("nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader").stdout
            self._log(event="prepared", worker=f"galaxy-{self.name}", gpu=gpu.decode(errors="replace").strip(), **times)
            self._ready = True

    def fresh(self, rel: str) -> None:
        self.prepare()
        q = shlex.quote(rel)
        if not self._told(f"cd ~/galaxy || exit 9; if [ -e {q} ]; then mv {q} {q}_interrupted_$(date +%s); fi; "
                          f"mkdir -p {q} && echo FRESH", b"FRESH"):
            raise ConnectionError(f"no answer from galaxy-{self.name}")

    def put(self, rel: str, data: bytes) -> None:
        q = shlex.quote(rel)
        if not self._told(f"cd ~/galaxy && mkdir -p $(dirname {q}) && cat > {q} && echo PUT", b"PUT", stdin=data):
            raise ConnectionError(f"could not send {rel} to galaxy-{self.name}")

    def _told(self, command: str, word: bytes, stdin: bytes | None = None) -> bool:
        """Whether the VM answered ``word``. The command must be safe to repeat."""
        for attempt in range(READ_TRIES):
            if word in self.ssh(command, stdin=stdin).stdout:
                return True
            if attempt + 1 < READ_TRIES:
                time.sleep(READ_WAIT)
        return False

    def run(self, args: list[str], env: dict, rel_log: str, timeout: float) -> None:
        from . import remote

        self.prepare()
        settings = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        cmd = ("cd ~/galaxy || exit 9; (while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) > /dev/null 2>&1 & "
               f"BEAT=$!; mkdir -p $(dirname {shlex.quote(rel_log)}); env {settings} timeout -k 30 {int(timeout)} "
               + remote.python(self.pool_job, "-m search.program_run " + " ".join(shlex.quote(x) for x in args))
               + f" > {shlex.quote(rel_log)} 2>&1; RC=$?; kill $BEAT; echo PROGRAM-RUN-RC=$RC")
        proc = self.ssh(cmd, timeout=timeout + 600)
        if b"PROGRAM-RUN-RC=" not in proc.stdout:
            raise ConnectionError(proc.stderr.decode(errors="replace")[-800:] or f"no answer from galaxy-{self.name}")

    def run_detached(self, args: list[str], env: dict, rel_log: str, timeout: float, poll: float = 60) -> None:
        """As ``run``, but detached on the VM, so that a long pass does not depend on one ssh session."""
        from . import remote
        from .pool import group_vms

        self.prepare()
        settings = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        rc = shlex.quote(rel_log + ".rc")
        inner = ("(while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) > /dev/null 2>&1 & BEAT=$!; "
                 f"env {settings} timeout -k 30 {int(timeout)} "
                 + remote.python(self.pool_job, "-m search.program_run " + " ".join(shlex.quote(x) for x in args))
                 + f" > {shlex.quote(rel_log)} 2>&1; echo $? > {rc}; kill $BEAT")
        proc = self.ssh(f"cd ~/galaxy || exit 9; mkdir -p $(dirname {shlex.quote(rel_log)}); rm -f {rc}; "
                        f"setsid nohup bash -c {shlex.quote(inner)} > /dev/null 2>&1 < /dev/null & echo STARTED")
        if b"STARTED" not in proc.stdout:
            raise ConnectionError(f"could not start the run on galaxy-{self.name}")
        deadline, polls = time.time() + timeout + 900, 0
        while time.time() < deadline:
            time.sleep(poll)
            polls += 1
            try:   # a failed look is not the end of the run
                got = self.ssh(f"cat ~/galaxy/{rc} 2>/dev/null", timeout=180).stdout.strip()
            except (subprocess.TimeoutExpired, ConnectionError):
                got = b""
            if got:
                return
            if polls % 10 == 0 and group_vms().get(self.name, ("", ""))[1] not in ("RUNNING", ""):
                raise ConnectionError(f"galaxy-{self.name} is no longer running")
        raise ConnectionError(f"no end of the run on galaxy-{self.name} within its limit")

    def read(self, rel: str, names) -> dict:
        """The named files that exist in ``rel``. No answer from the VM raises ConnectionError, so that a lost fetch is
        not mistaken for a run without files."""
        q = shlex.quote(rel)
        listing = " ".join(shlex.quote(n) for n in names)
        for attempt in range(READ_TRIES):
            proc = self.ssh(f"cd ~/galaxy/{q} 2>/dev/null || exit 0; for f in {listing}; do "
                            f"if [ -f \"$f\" ] && [ ! -L \"$f\" ]; then echo \"==FILE $f\"; head -c {FETCH_BYTES} \"$f\" | base64 -w0; "
                            "echo; fi; done", timeout=600)
            if proc.returncode == 0:
                break
            if attempt + 1 < READ_TRIES:
                time.sleep(READ_WAIT)
        else:
            raise ConnectionError(f"could not read {rel} from galaxy-{self.name} ({READ_TRIES} tries): "
                                  + proc.stderr.decode(errors="replace")[-300:])
        out, lines = {}, proc.stdout.decode(errors="replace").splitlines()
        for i, line in enumerate(lines):
            if line.startswith("==FILE ") and i + 1 < len(lines) and line[7:] in names:
                try:
                    out[line[7:]] = b64decode(lines[i + 1])
                except ValueError:
                    pass
        return out

    @contextmanager
    def gate_route(self, gate):
        tunnel = subprocess.Popen([str(REPO / "cloud" / "reverse_tunnel.sh"), self.name, str(VM_GATE_PORT),
                                   str(gate.port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True)
        try:
            for _ in range(30):
                if tunnel.poll() is not None:
                    break
                probe = self.ssh(f"timeout 3 bash -c '</dev/tcp/127.0.0.1/{VM_GATE_PORT}' && echo OPEN", timeout=60)
                if b"OPEN" in probe.stdout:
                    yield f"http://127.0.0.1:{VM_GATE_PORT}"
                    return
                time.sleep(2)
            raise ConnectionError(f"no tunnel to the proposer gate from galaxy-{self.name}")
        finally:
            try:
                os.killpg(tunnel.pid, 15)
            except OSError:
                pass
            tunnel.wait()

    def close(self):
        pass   # the endpoint stays up, the pool lets the VM go


def run_setup(machine, command: str) -> None:
    """Run the set-up, which must print ``SETUP-RC=0``. It is safe to repeat, so there are two tries."""
    tries = []
    for attempt in (1, 2):
        try:
            proc = machine.ssh(command + "; echo SETUP-RC=$?", timeout=3 * 3600)
        except ConnectionError as exc:
            tries.append({"try": attempt, "ssh_exit": None, "ssh_stderr": str(exc)[-500:]})
            continue
        if b"SETUP-RC=0" in proc.stdout:
            if tries:
                machine._log(event="set-up answered on the second try", worker=f"galaxy-{machine.name}", first=tries[0])
            return
        rc = re.search(rb"SETUP-RC=(\d+)", proc.stdout)
        tries.append({"try": attempt, "ssh_exit": proc.returncode, "setup_rc": int(rc.group(1)) if rc else None,
                      "ssh_stderr": proc.stderr.decode(errors="replace")[-500:]})
    try:
        tail = machine.ssh("tail -n 20 ~/setup.log").stdout.decode(errors="replace")
    except ConnectionError as exc:
        tail = f"(no tail: {exc})"
    raise RuntimeError(f"set-up failed on galaxy-{machine.name} after 2 tries: {json.dumps(tries)}\n{tail}")


PART_EVENTS = REPO / "runs" / "program_search_events.log"   # failed parts of a pass are reported here


def part_event(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(f"[{time.strftime('%H:%M:%S', time.gmtime())}] change:\n> {line}\n")


def split_ranges(total: int, parts: int) -> list[tuple[int, int]]:
    """Position ranges that depend on ``total`` and ``parts`` alone, so that finished parts can be reused."""
    bounds = [round(i * total / parts) for i in range(parts + 1)]
    return [(bounds[i], bounds[i + 1]) for i in range(parts)]


@contextmanager
def pass_lock(folder: Path):
    """Yields False while another process holds ``folder/split_pass.lock``."""
    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    fh = open(folder / "split_pass.lock", "a")
    try:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    finally:
        fh.close()


def run_split(ranges, reuse, take, run_part, workers, job: str, label: str, events: Path) -> list[dict]:
    """Run the parts of a split pass, each on its own VM, and return one record per part.

    ``reuse(i)`` returns the finished record of an earlier attempt or None, ``take(n)`` gets VMs for the rest. A failed
    part loses its VM at once and is reported in ``events``, while the others go on."""
    results: dict[int, dict] = {}
    for i in range(len(ranges)):
        rec = reuse(i)
        if rec is not None:
            results[i] = dict(rec, reused=True)
    pending = [i for i in range(len(ranges)) if i not in results]
    got, why = [], "no VM came up for it"
    if pending:
        try:
            got = list(take(len(pending)))[:len(pending)]
        except Exception as exc:   # noqa: BLE001  (no VM: the parts are told as not run)
            why = f"no VM: {type(exc).__name__}: {exc}"[-500:]
    assigned = dict(zip(pending, got))
    for i in pending[len(got):]:
        results[i] = {"state": "not run", "error": why}
        part_event(events, f"PART FAILED {job} part {i + 1} ({label} ids {ranges[i][0]}-{ranges[i][1]}): not run, {why}")

    def one(i):
        worker, started = assigned[i], time.time()
        try:
            rec = run_part(worker, i)
        except (Exception, SystemExit) as exc:   # noqa: BLE001  (every failure of a part is that part's record)
            rec = {"state": "failed", "failure": "exception", "error": f"{type(exc).__name__}: {exc}"[-3000:]}
        rec = dict(rec, worker=worker, part_wall_seconds=round(time.time() - started))
        results[i] = rec
        if rec.get("state") != "done":
            reason = " ".join(str(rec.get("error") or rec.get("failure") or rec.get("state")).split())[:300]
            part_event(events, f"PART FAILED {job} part {i + 1} ({label} ids {ranges[i][0]}-{ranges[i][1]}) on "
                               f"galaxy-{worker}: {reason}")
            try:
                workers.drop(worker, f"part {i + 1} of a split pass failed")
            except Exception as exc:   # noqa: BLE001
                part_event(events, f"PART FAILED {job} part {i + 1}: galaxy-{worker} NOT deleted ({exc}); delete it by hand")
        else:
            try:
                workers.part_done(worker)
            except Exception as exc:   # noqa: BLE001
                part_event(events, f"PART DONE {job} part {i + 1}: galaxy-{worker} not let go ({exc}); check it")

    threads = [threading.Thread(target=one, args=(i,)) for i in assigned]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return [results[i] for i in range(len(ranges))]


class SyntheticWorkers:
    def __init__(self, n: int, root: Path, sizes: dict, unparsed_share: float, multi_image: bool = True):
        from .program_synthetic import FakeEndpoint, SyntheticData

        data = SyntheticData(**sizes)
        self.machines = {f"synthetic-{i + 1}": StandIn(f"synthetic-{i + 1}", Path(root) / f"synthetic-{i + 1}",
                                                       FakeEndpoint(data, unparsed_share, multi_image))
                         for i in range(n)}

    def take(self, want: int) -> list[str]:
        return list(self.machines)[:max(1, want)]

    def machine(self, worker: str):
        return self.machines[worker]

    def reused_from(self, worker: str):
        return None

    dropped: list | None = None
    finished: list | None = None

    def drop(self, worker: str, why: str) -> None:
        self.dropped = (self.dropped or []) + [(worker, why)]

    def part_done(self, worker: str) -> None:
        self.finished = (self.finished or []) + [worker]

    def close(self):
        for m in self.machines.values():
            m.close()


class IdleRule:
    """Deletes workers that no generation has held for ``limit`` seconds, except the first VM. A worker to delete is
    reserved under the lock of ``take``, so it cannot be handed to a candidate."""

    def __init__(self, pool, first: str, limit: float = 600, clock=time.time, log=None):
        self.pool, self.first, self.limit, self.clock = pool, first, limit, clock
        self.held: set[str] = set()
        self.idle_since: dict[str, float] = {}
        self.lock = threading.Lock()
        self.deleting = threading.Lock()   # held during a deletion, always taken before ``lock``
        self.log = log or (lambda **row: None)

    def take(self, take_fn, want: int) -> list[str]:
        """Waits for a running deletion, so that the pool makes new VMs for those that are going."""
        with self.deleting, self.lock:
            got = take_fn(want)
            self.held.update(got)
            for w in got:
                self.idle_since.pop(w, None)
            return got

    def join_late(self, want: int) -> list[str]:
        """Free workers that came up after the generation started."""
        with self.deleting, self.lock:
            if want > 0 and hasattr(self.pool, "grow"):
                self.pool.grow(len(self.held) + want)
            got = [w for w in self.pool.free() if w not in self.held][:max(0, want)]
            self.held.update(got)
            for w in got:
                self.idle_since.pop(w, None)
            return got

    def release(self, workers) -> None:
        with self.lock:
            now = self.clock()
            for w in workers:
                self.held.discard(w)
                self.idle_since[w] = now

    def sweep(self) -> list[str]:
        with self.deleting:
            return self._sweep()

    def _sweep(self) -> list[str]:
        with self.lock:
            now = self.clock()
            running = {n for n, (_, status) in self.pool.members().items() if status == "RUNNING"}
            going = []
            for w in sorted(running - self.held - {self.first}):
                since = self.idle_since.setdefault(w, now)
                if now - since >= self.limit:
                    reserved = self.pool.dir / "reserved" / w
                    reserved.parent.mkdir(parents=True, exist_ok=True)
                    reserved.write_text(str(os.getpid()))
                    going.append(w)
            for w in set(self.idle_since) - running:
                self.idle_since.pop(w)
        if going:
            self.pool.delete(going)
            for w in going:
                (self.pool.dir / "reserved" / w).unlink(missing_ok=True)
                self.idle_since.pop(w, None)
                self.log(event="deleted, no candidate for 10 minutes", worker=f"galaxy-{w}")
        return going


def _program_pool_class():
    from .pool import Pool

    class ProgramPool(Pool):
        """A pool that exchanges no VMs with other jobs. Its members are ``galaxy-ps-<job>`` and ``-w2`` to ``-w4``."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.own_only = True   # as GALAXY_POOL_OWN_VMS_ONLY=1

        def _wait_for_handover(self, name, seconds):
            time.sleep(min(seconds, 60))
            return None

        def _take_over(self, *args, **kwargs):
            raise RuntimeError("the search over programs takes over no VM")

        def offer(self, vm):
            return None

    return ProgramPool


class VMWorkers:
    """The search's own pool. The first VM is made with ``cloud/launch.sh``, the others from a snapshot of its disk."""

    def __init__(self, job: str, model: str, size: int, max_hours: float, out: Path, first_zone: int = 0,
                 pool_job: str | None = None):
        from . import remote

        self.job, self.model, self.max_hours, self.out = job, model, max_hours, out
        self.pool_job = pool_job or f"ps-{job}"
        remote.mark_pixi(self.pool_job, like=job)   # all steps run in the locked pixi environments
        self.pool = _program_pool_class()(self.pool_job, size, max_hours)
        self.machines: dict[str, VM] = {}
        self.lock = threading.Lock()
        self.first_zone = first_zone
        self.first_lock = threading.Lock()
        threading.Thread(target=self.ensure_first, daemon=True).start()   # up by the time the first files are proposed
        self.idle = IdleRule(self.pool, self.pool_job, log=self.log)
        self.stop_sweeps = threading.Event()
        threading.Thread(target=self._sweeps, daemon=True).start()

    def _sweeps(self):
        while not self.stop_sweeps.wait(60):
            try:
                self.idle.sweep()
            except Exception as exc:   # the next sweep tries again
                self.log(event="idle sweep failed", error=repr(exc)[-300:])

    def release(self, workers) -> None:
        self.idle.release(workers)

    def join_late(self, want: int) -> list[str]:
        return self.idle.join_late(want)

    def log(self, **row):
        with self.lock, open(self.out / "machines.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def ensure_first(self) -> None:
        """The pool makes only the other VMs."""
        with self.first_lock:
            self._ensure_first()

    def _ensure_first(self) -> None:
        from .pool import group_vms, reachable

        name = self.pool_job
        if name in group_vms():
            return
        t0, tries = time.time(), 0
        while True:
            tries += 1
            proc = subprocess.run([str(REPO / "cloud" / "launch.sh"), name, str(int(self.max_hours)), "20", "fallback",
                                   str(self.first_zone + tries - 1)], capture_output=True, text=True)
            if proc.returncode in (0, 3):
                break
            self.log(event="no zone had a GPU", worker=f"galaxy-{name}", tries=tries)
            time.sleep(120)
        zone = re.search(r"created \S+ in (\S+)", proc.stdout)
        for _ in range(60):
            if reachable(name, 30):
                break
            time.sleep(10)
        row = dict(event="created", worker=f"galaxy-{name}", zone=zone.group(1) if zone else group_vms().get(name, ("?",))[0],
                   tries=tries, seconds_to_ready=round(time.time() - t0), provisioning="standard")
        self.pool.log(**row)
        self.log(**row)

    def take(self, want: int) -> list[str]:
        self.ensure_first()
        return self.idle.take(self.pool.take, want)

    def machine(self, worker: str) -> VM:
        with self.lock:
            if worker not in self.machines:
                self.machines[worker] = VM(self.job, self.pool_job, self.model, worker, self.log)
            return self.machines[worker]

    def zone_of(self, worker: str) -> str | None:
        from .pool import group_vms

        return group_vms().get(worker, (None,))[0]

    def reused_from(self, worker: str):
        return None

    def drop(self, worker: str, why: str) -> None:
        self.pool.stop_keep_alive(worker)
        self.pool.delete([worker])
        self.log(event="deleted at once", worker=f"galaxy-{worker}", why=why)

    def part_done(self, worker: str) -> None:
        """Delete a clone. The first VM only loses its heartbeat, because the caller may still use it."""
        self.pool.stop_keep_alive(worker)
        if worker != self.pool_job:
            self.pool.delete([worker])
            self.log(event="deleted after its part of a split pass", worker=f"galaxy-{worker}")

    def keep_first_only(self) -> list[str]:
        """The first VM stays for scoring the winner."""
        self.stop_sweeps.set()
        others = [n for n in self.pool.members() if n != self.pool_job]
        self.pool.delete(others)
        for n in others:
            self.log(event="deleted after the search", worker=f"galaxy-{n}")
        proc = subprocess.run([str(REPO / "cloud" / "clone.sh"), "forget", self.pool_job], capture_output=True, text=True)
        self.log(event="snapshot deleted after the search", snapshot=f"galaxy-{self.pool_job}-disk", ok=proc.returncode == 0)
        return others

    def delete_all(self) -> None:
        self.stop_sweeps.set()
        names = list(self.pool.members())
        if names:
            self.pool.delete(names)
            for n in names:
                self.log(event="deleted when the search stopped", worker=f"galaxy-{n}")
        subprocess.run([str(REPO / "cloud" / "clone.sh"), "forget", self.pool_job], capture_output=True)

    def close(self):
        self.stop_sweeps.set()
        self.pool.close()


# the search
class Search:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out) if a.out else REPO / "runs" / a.job / "program_search"
        (self.out / "candidates").mkdir(parents=True, exist_ok=True)
        self.path = self.out / "candidates.jsonl"
        self.pool_job = a.job if a.synthetic else (getattr(a, "pool_job", None) or f"ps-{a.job}")
        self.rel = f"runs/{self.pool_job}/program_search"   # run folders inside a machine's checkout
        if a.synthetic:
            from .program_synthetic import SYNTHETIC_PROMPT

            self.model = "a synthetic stand-in model"
            self.sizes = {"n_pool": a.synthetic_pool, "n_val": max(a.val_n + 20, 40)}
            self.workers = SyntheticWorkers(a.workers, self.out / "machines", self.sizes, a.unparsed_share)
            self.stored_prompt = SYNTHETIC_PROMPT.encode()   # on a VM this is results/jobs/<job>/prompts/d.txt
        else:
            self.model = model_of(a.job)
            self.sizes = None
            self.workers = VMWorkers(a.job, self.model, a.workers, a.max_hours, self.out, a.first_zone, self.pool_job)
            self.stored_prompt = None
        self.limits = dict(trial_seconds=a.trial_seconds, trial_n=a.trial_n, optimise_seconds=a.optimise_seconds,
                           score_seconds=a.score_seconds, val_n=a.val_n)
        self._gate = None
        self._gate_lock = threading.Lock()
        self.setup_reopen("A")

    reopen = None

    def setup_reopen(self, variant: str) -> None:
        """With ``--reopen``: prepare the lost generations and stop the loop after the last of them."""
        if not getattr(self.a, "reopen", False):
            return
        spec = REOPEN.get((self.a.job, variant))
        if spec is None:
            raise SystemExit(f"refused: no reopening is specified for {self.a.job}, variant {variant}")
        self.reopen = reopen_prepare(self.out, spec)
        self.path = self.out / REOPEN_WORK
        self.a.generations = max(self.reopen["generations"])

    @property
    def gate(self):
        from .proposer_gate import Gate
        from .reflect import _scratch

        with self._gate_lock:
            if self._gate is None:   # images go where the proposer command can open them
                self._gate = Gate(_scratch() / "gate_images", log_dir=self.out / "gate")
            return self._gate

    def close(self):
        self.workers.close()
        if self._gate is not None:
            self._gate.shutdown()

    def keep(self, round_no: int, revision: int, text: str) -> str:
        name = f"candidates/{round_no:02d}_v{revision}_{candidate_hash(text)}.py"
        (self.out / name).write_text(text)
        return name

    def target_args(self, machine, rel: str) -> list[str]:
        args = ["--api-base", machine.api_base, "--served-name", machine.served]
        if self.sizes:
            machine.put(f"{rel}/stored_prompt_in.txt", self.stored_prompt)
            return args + ["--synthetic", json.dumps(self.sizes), "--prompt-file", f"{rel}/stored_prompt_in.txt"]
        return args + ["--job", self.a.job]

    def fetch(self, machine, rel: str, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in machine.read(rel, FETCH).items():
            (folder / name).write_bytes(data)

    # replaced by variant B (search/text_search.py)
    uses_gate = True   # a candidate has a proposer token from its trial to the end of its optimisation step

    def check(self, text: str, given: bool) -> list[str]:
        return check_source(text)

    def trial_extra(self, base: str) -> list[str]:
        return []

    def after_trial(self, worker: str, text: str, folder: Path, token: str | None, row: dict, round_no: int,
                    tokens: list, base: str) -> dict:
        """Optimisation step and scoring, run once more if the machine or the tunnel fails."""
        def optimise_then_score(token):
            rec = self.program_run(worker, text, folder, "optimise", token)
            self.gate.close(token)   # no proposer while scoring
            if rec.get("state") != "optimised":
                return rec
            return self.program_run(worker, text, folder, "score")

        rec = optimise_then_score(token)
        if rec.get("failure") == "endpoint":   # the VM or the tunnel failed, not the file
            row["connection_retries"] = 1
            time.sleep(30 if not self.a.synthetic else 0)
            token = self.gate.open(self.out / f"round_{round_no:02d}" / "gate", f"round {round_no}, again")
            tokens.append(token)
            rec = optimise_then_score(token)
        return rec

    def program_run(self, worker: str, text: str, folder: Path, step: str, token: str | None = None,
                    extra: list[str] = ()) -> dict:
        """One run of ``search/program_run.py`` on the worker's machine. Returns its record."""
        machine = self.workers.machine(worker)
        rel = f"{self.rel}/{folder.relative_to(self.out).as_posix()}"
        limit = {"trial": self.limits["trial_seconds"] * 2 + 900,
                 "optimise": self.limits["optimise_seconds"] + 4200,
                 "score": self.limits["score_seconds"] + 4200, "record": self.limits.get("record_seconds", 300) + 3600,
                 "score_b": self.limits["score_seconds"] + 4200}[step]
        try:
            if step in ("trial", "optimise", "record"):   # steps that start in an empty folder
                machine.fresh(rel)
            machine.put(f"{rel}/candidate.py", text.encode())
            args = (["--candidate", f"{rel}/candidate.py", "--out", rel] + self.target_args(machine, rel)
                    + ["--trial-n", str(self.limits["trial_n"]), "--trial-seconds", str(self.limits["trial_seconds"]),
                       "--optimise-seconds", str(self.limits["optimise_seconds"]),
                       "--score-seconds", str(self.limits["score_seconds"]), "--val-n", str(self.limits["val_n"])]
                    + {"trial": ["--trial-only"], "optimise": ["--no-trial", "--optimise-only"],
                       "score": ["--no-trial", "--score-only"], "record": ["--record-only"],
                       "score_b": ["--no-trial", "--no-optimise"]}[step] + list(extra))
            route = machine.gate_route(self.gate) if token else nullcontext(None)
            with route as url:
                env = {"PROPOSER_GATE": url, "PROPOSER_GATE_TOKEN": token} if token else {}
                machine.run(args, env, f"{rel}/log.txt", limit)
            self.fetch(machine, rel, folder)
        except ConnectionError as exc:
            return {"state": "failed", "failure": "endpoint", "error": str(exc)}
        try:
            return json.loads((folder / "record.json").read_text())
        except (OSError, ValueError):
            log = (folder / "log.txt").read_text(errors="replace") if (folder / "log.txt").exists() else ""
            return {"state": "failed", "failure": "harness", "error": log[-3000:] or "the run left no record"}

    def repair(self, text: str, error: str, what: str) -> str | None:
        request = (BACKGROUND.split("THE INTERFACE")[0].format(
            model=self.model, trial=int(self.limits["trial_seconds"]), trial_n=self.limits["trial_n"],
            optimise=int(self.limits["optimise_seconds"]), score=int(self.limits["score_seconds"]),
            stdlib=", ".join(sorted(__import__("search.program_check", fromlist=["STDLIB"]).STDLIB)))
            + "THE INTERFACE (search/program_api.py)\n" + interface_text() + "\n\n"
            + REPAIR.format(what=what, error=for_proposer(error[-2500:]), source=for_proposer(text)))
        fixed = re.findall(r"```(?:python|py)?\n(.*?)\n```", run_proposer(request, timeout=1200, retries=2), flags=re.S)
        return max(fixed, key=len).rstrip() + "\n" if fixed else None

    def run_slot(self, slot: int, cand, ctx: dict) -> dict:
        """Source check and trial with their repairs, then the run. Returns the candidate's row."""
        gen_dir, round_no = ctx["gen_dir"], ctx["first_round"] + slot
        saved, progress_path = gen_dir / f"slot_{slot + 1}.json", gen_dir / f"slot_{slot + 1}_progress.json"
        if saved.exists():
            return json.loads(saved.read_text())
        row = {"round": round_no, "generation": ctx["generation"], "slot": slot + 1, "generation_size": ctx["size"],
               "seen": ctx["seen"], "parent": ctx["best"]["candidate"] if ctx["best"] else None,
               "best_rmse_before": ctx["best"]["val_rmse"] if ctx["best"] else None,
               "proposer": os.environ.get("PROPOSER_NAME", "unnamed"), "revisions": [],
               "placement": ctx["placement"], "val_n": self.limits["val_n"]}
        start = time.time()
        with ctx["lock"]:
            ctx["waiting"] += 1
        worker = ctx["workers"].get()
        with ctx["lock"]:
            ctx["waiting"] -= 1
        token, tokens = None, []
        try:
            row.update(worker=worker, worker_reused_from=self.workers.reused_from(worker),
                       worker_zone=self.workers.zone_of(worker) if hasattr(self.workers, "zone_of") else None)
            if cand is None:   # fewer files in the reply than places
                row.update(candidate=None, source_file=None, based_on=None, reason=None, proposer_setting=ctx["setting"],
                           idea=None, state="failed", failure="no file from the proposer",
                           error="the proposer's reply held fewer files than places", val_rmse=None, repairs=0)
                return self._finish(row, saved, start)
            text, reason, base = cand
            read_by = gen_dir / "read_by.json"
            if read_by.exists():   # found by the tolerant reader
                row.update(json.loads(read_by.read_text()).get(candidate_hash(text), {}))
            given = base.startswith("given:")
            row.update(reason=reason, based_on="given" if given else base,
                       proposer_setting=GIVEN if given else ctx["setting"])
            if given:
                row["given_file"] = base[6:]
            prog = json.loads(progress_path.read_text()) if progress_path.exists() else \
                {"text": text, "check_repairs": 0, "trial_repairs": 0, "revisions": [], "trial_passed": False}
            if progress_path.exists() and prog.get("trial_passed"):
                row["driver_loss"] = "interrupted after its trial; the run was started again from the beginning"
            if not prog.get("failed") and self.uses_gate:
                token = self.gate.open(self.out / f"round_{round_no:02d}" / "gate", f"round {round_no}")
                tokens.append(token)
            while not prog["trial_passed"]:
                text = prog["text"]
                name = self.keep(round_no, len(prog["revisions"]), text)
                problems = self.check(text, given)
                if problems:
                    kind, error, count = "source check", "refused by the source check: " + "; ".join(problems), "check_repairs"
                else:
                    trial = self.program_run(worker, text, self.out / f"round_{round_no:02d}" / f"trial_v{len(prog['revisions'])}",
                                             "trial", token, self.trial_extra(base))
                    if trial["state"] == "trial passed":
                        prog["trial_passed"] = True
                        prog["trial"] = {k: trial.get(k) for k in ("trial", "seconds", "model_calls", "proposer_calls")}
                        progress_path.write_text(json.dumps(prog))
                        break
                    if trial.get("failure") == "endpoint":
                        raise ConnectionError(trial.get("error"))
                    kind, error, count = "trial", trial.get("error") or "the trial failed", "trial_repairs"
                prog["revisions"].append({"file": name, "kind": kind, "error": error[-1500:]})
                if given or prog[count] >= REPAIRS:
                    prog["failed"] = {"kind": kind, "error": error}
                    progress_path.write_text(json.dumps(prog))
                    break
                what = ("was refused by the source check before it ran" if kind == "source check" else
                        f"failed its short trial ({self.limits['trial_n']} program-pool galaxies, optimisation step at most "
                        f"{int(self.limits['trial_seconds'])} s)")
                fixed = self.repair(text, error, what)
                prog[count] += 1
                if fixed is None:
                    prog["failed"] = {"kind": kind, "error": error + "\n(the repair reply held no file)"}
                    progress_path.write_text(json.dumps(prog))
                    break
                prog["text"] = fixed
                progress_path.write_text(json.dumps(prog))
            text = prog["text"]
            row["revisions"] = prog["revisions"]
            row.update(check_repairs=prog["check_repairs"], trial_repairs=prog["trial_repairs"],
                       repairs=prog["check_repairs"] + prog["trial_repairs"], candidate=candidate_hash(text),
                       source_file=self.keep(round_no, len(prog["revisions"]) if not prog.get("failed") else
                                             len(prog["revisions"]) - 1, text), **declared(text))
            if row.get("idea") is None and reason:
                row["idea"] = reason
            parent = ctx["by_id"].get(base) or (None if given else ctx["best"])
            parent_text = (self.out / parent["source_file"]).read_text() if parent and parent.get("source_file") else ""
            row.update(diff_against=parent["candidate"] if parent else None,
                       diff_vs_parent="".join(difflib.unified_diff(parent_text.splitlines(True), text.splitlines(True),
                                                                   "parent", "candidate", n=2)) if parent else "")
            if prog.get("failed"):
                failure = prog["failed"]["kind"]
                row.update(state="failed", failure=failure, val_rmse=None,
                           error=f"failed before its run ({row['repairs']} repairs): " + prog["failed"]["error"][-1200:])
                return self._finish(row, saved, start)
            row["trial"] = (prog.get("trial") or {}).get("trial")
            folder = self.out / f"round_{round_no:02d}" / "run"
            rec = self.after_trial(worker, text, folder, token, row, round_no, tokens, base)
            row.update({k: rec.get(k) for k in ("has_optimise", "optimisers", "optimise", "seconds", "model_calls",
                                                "proposer_calls", "sampled_calls", "sample_seeds", "refused_calls",
                                                "ids_read", "stored_prompt_sha256", "limits", "versions")})
            row["model_calls_trial"] = ((prog.get("trial") or {}).get("model_calls") or {}).get("trial")
            row["proposer_calls_trial"] = ((prog.get("trial") or {}).get("proposer_calls") or {}).get("trial")
            row["run_folder"] = str(folder.relative_to(self.out))
            row["machine_folder"] = f"{self.rel}/{row['run_folder']}"
            if rec.get("state") == "done":
                row.update(state="done", failure=None, error=None, val_rmse=float(rec["val"]["rmse"]),
                           rmse_per_question=rec["val"]["rmse_per_question"], val_unparsed=rec["val_unparsed"],
                           val_constant_rmse=rec["val_constant_rmse"], val_collapsed=rec["val_collapsed"],
                           val_checks=rec["val_checks"])
            else:
                row.update(state="failed", failure=rec.get("failure"), error=(rec.get("error") or "")[-1500:], val_rmse=None)
            return self._finish(row, saved, start)
        except ConnectionError as exc:
            row.update(state="failed", failure="endpoint", error=str(exc)[-1500:], val_rmse=None)
            row.setdefault("candidate", candidate_hash(cand[0]) if cand else None)
            return self._finish(row, saved, start)
        finally:
            if tokens:
                for t in tokens:
                    self.gate.close(t)
                row["gate_calls"] = sum(self.gate.stats(t)["calls"] for t in tokens)
                row["gate_refused"] = sum(self.gate.stats(t)["refused"] for t in tokens)
                if saved.exists():
                    saved.write_text(json.dumps(row))
            ctx["workers"].put(worker)

    def _finish(self, row: dict, saved: Path, start: float) -> dict:
        row["eval_seconds"] = round(time.time() - start, 1)
        row.setdefault("repairs", len(row.get("revisions", [])))
        saved.write_text(json.dumps(row))
        return row

    # the loop
    def propose(self, k: int, rows: list[dict], gen_dir: Path, generation: int, given: list[str]) -> list:
        """``k`` new files from at most two requests, with ``None`` for those still missing."""
        cands, tried = [], {r.get("candidate") for r in rows}
        for attempt in range(2):
            need = k - len(cands)
            if need <= 0:
                break
            left = self.a.rounds - len(rows) - (len(given) + k)
            request = prompt_for(need, rows, self.out, generation, self.a.rounds // self.a.generation_size, max(0, left),
                                 self.model, given)
            (gen_dir / f"request_{attempt + 1}.txt").write_text(request)
            reply = run_proposer(request, timeout=2400, retries=2)
            (gen_dir / f"reply_{attempt + 1}.txt").write_text(reply)
            for text, reason, base in parse_reply(reply):
                if candidate_hash(text) not in tried and len(cands) < k:
                    tried.add(candidate_hash(text))
                    cands.append((text, reason, base))
        if len(cands) < k:
            fill_from_saved_replies(cands, k, tried, gen_dir)
        return cands + [None] * (k - len(cands))

    def run(self) -> dict:
        a = self.a
        rows = read_rows(self.path)
        generation = max((r["generation"] for r in rows), default=0)
        while len(rows) < a.rounds:
            if a.generations and generation >= a.generations:
                break
            if not self.may_start_generation(generation + 1, rows):
                self.stopped_by_gate = True
                break
            generation += 1
            started = time.time()
            gen_dir = self.out / f"generation_{generation:02d}"
            gen_dir.mkdir(exist_ok=True)
            plan = gen_dir / "candidates.json"
            adopted = plan.exists()
            setting = generation_setting(gen_dir, adopted)
            size = min(a.generation_size, a.rounds - len(rows))
            if adopted:   # already proposed before an interruption
                cands = [None if c is None else tuple(c) for c in json.loads(plan.read_text())]
            else:
                given_done = any(r.get("given_file") for r in rows)
                cands = []
                if generation == 1 and not given_done and a.given:
                    cands.append(((REPO / a.given).read_text(), "given file " + a.given, "given:" + a.given))
                cands += self.propose(size - len(cands), rows, gen_dir, generation,
                                      [a.given] if cands else [])
                plan.write_text(json.dumps(cands, indent=1))
            proposer_seconds = round(time.time() - started)
            workers = self.workers.take(len(cands))
            free: queue.Queue = queue.Queue()
            for w in workers:
                free.put(w)
            placement = (f"side by side on {len(workers)} machines" if len(workers) >= len(cands) else
                         f"one after another on {len(workers)} machine" + ("s" if len(workers) > 1 else ""))
            (gen_dir / "workers.json").write_text(json.dumps({"workers": workers, "placement": placement}))
            best = winner_of(rows)
            ctx = {"gen_dir": gen_dir, "generation": generation, "size": len(cands), "first_round": len(rows) + 1,
                   "seen": [r["candidate"] for r in rows], "best": best, "by_id": {r["candidate"]: r for r in rows},
                   "setting": setting, "workers": free, "placement": placement, "lock": threading.Lock(), "waiting": 0}
            new_rows: list = [None] * len(cands)

            def one(i):
                try:
                    new_rows[i] = self.run_slot(i, cands[i], ctx)
                except Exception as exc:   # an error of the harness itself
                    new_rows[i] = self._finish({"round": ctx["first_round"] + i, "generation": generation, "slot": i + 1,
                                                "generation_size": len(cands), "state": "failed", "failure": "harness",
                                                "error": repr(exc)[-1500:], "val_rmse": None,
                                                "candidate": candidate_hash(cands[i][0]) if cands[i] else None},
                                               gen_dir / f"slot_{i + 1}.json", time.time())

            threads = [threading.Thread(target=one, args=(i,)) for i in range(len(cands))]
            for t in threads:
                t.start()
            joined = []
            while any(t.is_alive() for t in threads):   # a worker that comes up late takes a waiting candidate
                threads[0].join(60)
                if hasattr(self.workers, "join_late") and any(t.is_alive() for t in threads):
                    with ctx["lock"]:
                        want = ctx["waiting"] - free.qsize()
                    for w in self.workers.join_late(want) if want > 0 else []:
                        joined.append(w)
                        workers.append(w)
                        free.put(w)
                        self.workers.log(event="joined a running generation", worker=f"galaxy-{w}", generation=generation)
            if joined:
                (gen_dir / "workers.json").write_text(json.dumps({"workers": workers, "placement": placement,
                                                                  "joined_late": joined}))
            for t in threads:
                t.join()
            fields = gen_dir / "row_fields.json"   # extra fields for the rows of a reopened generation
            if fields.exists():
                for r in new_rows:
                    r.update(json.loads(fields.read_text()))
            if hasattr(self.workers, "release"):
                self.workers.release(workers)   # starts the clock of the idle rule
            for r in new_rows:
                r["new_best"] = r["state"] == "done" and (best is None or r["val_rmse"] < best["val_rmse"])
                if r["new_best"]:
                    best = r
            with open(self.path, "a") as fh:
                for r in new_rows:
                    fh.write(json.dumps(r) + "\n")
            rows = read_rows(self.path)
            with open(self.out / "generations.jsonl", "a") as fh:
                fh.write(json.dumps({"generation": generation, "size": len(cands), "adopted": adopted, "workers": workers,
                                     "placement": placement, "proposer_seconds": proposer_seconds,
                                     "rounds": [r["round"] for r in new_rows], "seconds": round(time.time() - started),
                                     "best_of_generation": min((r["val_rmse"] for r in new_rows if r["state"] == "done"),
                                                               default=None)}) + "\n")
            self.after_generation(generation, {"candidates": len(new_rows), "workers": workers,
                                               "seconds": round(time.time() - started),
                                               "proposer_seconds": proposer_seconds})
        return self.finish_reopened(rows) if self.reopen else self.finish(rows)

    def may_start_generation(self, generation: int, rows: list[dict]) -> bool:
        """Variant B can stop the search here."""
        return True

    def after_generation(self, generation: int, info: dict) -> None:
        """Hook for variant B, called once the rows are written."""

    def score_winner(self, split: str, winner_check: str | None, n: int | None, parts: int = 1) -> dict:
        """Score the saved winner once on ``split``, with ``parts`` > 1 on several VMs at the same time."""
        winner = self.out / "winner"
        if not (winner / "candidate.py").exists() or not (winner / "program.json").exists():
            raise SystemExit(f"no saved winner in {winner}")
        if split in TEST_SPLITS:
            check = json.loads(Path(winner_check).read_text()) if winner_check and Path(winner_check).is_file() else {}
            if check.get("passed") is not True or check.get("candidate") not in (
                    None, candidate_hash((winner / "candidate.py").read_text())):
                raise SystemExit(f"refused: the {split} split is scored only for a winner whose reading passed "
                                 "(--winner-check <winner_check.json> with passed: true)")
        if parts > 1:
            return self._score_parts(split, winner_check, n, parts)
        worker = self.workers.take(1)[0]
        return self._score_on(worker, split, winner_check, n, f"scored_{split}")

    def _score_on(self, worker: str, split: str, winner_check: str | None, n: int | None, name: str,
                  ids: tuple[int, int] | None = None) -> dict:
        """Score the saved winner on ``worker`` into ``<out>/<name>``. ``ids`` limits it to a range of positions."""
        winner = self.out / "winner"
        machine = self.workers.machine(worker)
        rel = f"{self.rel}/{name}"
        folder = self.out / name
        try:
            machine.fresh(rel)
            for name in ("candidate.py", "program.json", "stored_prompt.txt"):
                if (winner / name).exists():
                    machine.put(f"{rel}/winner/{name}", (winner / name).read_bytes())
            args = ["--score-saved", f"{rel}/winner", "--split", split, "--out", f"{rel}/out"] \
                + self.target_args(machine, rel) + (["--n", str(n)] if n else []) \
                + (["--ids", f"{ids[0]}:{ids[1]}"] if ids else [])
            if winner_check:
                machine.put(f"{rel}/winner_check.json", Path(winner_check).read_bytes())
                args += ["--winner-check", f"{rel}/winner_check.json"]
            summary = json.loads((self.out / "summary.json").read_text()) if (self.out / "summary.json").exists() else {}
            per_image = summary.get("winner_seconds_per_image") or 5.0
            galaxies = (ids[1] - ids[0]) if ids else (n or SPLIT_SIZES[split])
            machine.run_detached(args, {}, f"{rel}/log.txt", galaxies * per_image * 3 + 7200)
            self.fetch(machine, f"{rel}/out", folder)
            self.fetch(machine, rel, folder)
        except ConnectionError as exc:
            return {"state": "failed", "failure": "endpoint", "error": str(exc)}
        if (folder / "record.json").exists():
            rec = json.loads((folder / "record.json").read_text())
            rec["worker"] = worker
            return rec
        log = (folder / "log.txt").read_text(errors="replace") if (folder / "log.txt").exists() else ""
        return {"state": "failed", "failure": "refused" if "refused" in log else "harness", "error": log[-3000:]}

    def _score_parts(self, split: str, winner_check: str | None, n: int | None, parts: int) -> dict:
        """One pass over ``split`` in consecutive ranges, one per VM. The joined predictions must hold every id once and
        are scored here as one pass."""
        from search.program_run import scored_predictions

        total = n or SPLIT_SIZES[split]
        t0 = time.time()
        pool = getattr(self.workers, "pool", None)
        if pool is not None:
            pool.wait = 3600   # making a clone can take longer than a generation would wait
        ranges = split_ranges(total, parts)
        k = len(ranges)
        folder = self.out / f"scored_{split}"
        events = self.out / "part_events.log" if self.a.synthetic else PART_EVENTS

        def reuse(i):
            old = self.out / f"scored_{split}/part_{i + 1}" / "record.json"
            if old.exists():
                rec = json.loads(old.read_text())
                if rec.get("state") == "done" and rec.get("ids_range") == list(ranges[i]):
                    return rec
            return None

        def run_part(worker, i):
            return self._score_on(worker, split, winner_check, None, f"scored_{split}/part_{i + 1}", ranges[i])

        with pass_lock(folder) as alone:
            if not alone:
                return {"state": "failed", "failure": "part",
                        "error": f"another start of this pass holds {folder / 'split_pass.lock'}; nothing done"}
            try:
                results = run_split(ranges, reuse, self.workers.take, run_part, self.workers, self.a.job,
                                    f"{split} pass", events)
            finally:
                if pool is not None:   # delete what is left of the pool, except the first VM
                    pool.close()
                    others = [w for w in pool.members() if w != self.workers.pool_job]
                    if others:
                        pool.delete(others)
                        for w in others:
                            self.workers.log(event="deleted after its part of a split pass", worker=f"galaxy-{w}")
                    subprocess.run([str(REPO / "cloud" / "clone.sh"), "forget", self.workers.pool_job],
                                   capture_output=True)
            info = {"split": split, "galaxies": total, "vms": sum(1 for r in results if not r.get("reused")
                                                                  and r.get("state") != "not run"),
                    "asked_for": parts,
                    "parts": [{"part": i + 1, "worker": f"galaxy-{results[i]['worker']}" if results[i].get("worker")
                               else None,
                               "zone": self.workers.zone_of(results[i]["worker"])
                               if hasattr(self.workers, "zone_of") and results[i].get("worker") else None,
                               "ids": list(ranges[i]), "state": results[i].get("state"),
                               "error": None if results[i].get("state") == "done" else
                               str(results[i].get("error") or results[i].get("failure"))[-1500:],
                               "score_seconds": (results[i].get("seconds") or {}).get("score"),
                               "wall_seconds": results[i].get("part_wall_seconds"),
                               "reused": bool(results[i].get("reused"))}
                              for i in range(k)],
                    "wall_seconds": round(time.time() - t0)}
            (folder / "split_parts.json").write_text(json.dumps(info, indent=1) + "\n")
            bad = [p["part"] for p in info["parts"] if p["state"] != "done"]
            if bad:
                return {"state": "failed", "failure": "part",
                        "error": f"parts not done: {bad} of {k} (see {folder / 'split_parts.json'}); the done parts are "
                                 "kept and a later start runs only the others", "split_parts": info}
        lines = []
        for i in range(k):
            lines += [line for line in (self.out / f"scored_{split}/part_{i + 1}" / "predictions.jsonl")
                      .read_text().splitlines() if line.strip()]
        ids = [json.loads(line)["id"] for line in lines]
        merged = folder / "predictions.jsonl"
        merged.write_text("\n".join(lines) + "\n")
        result = scored_predictions(split, total, merged, synthetic=self.sizes)
        if result["ids"] != ids or len(set(ids)) != total or len(ids) != total:
            return {"state": "failed", "failure": "merge",
                    "error": f"{len(ids)} ids, {len(set(ids))} distinct, {total} wanted, order as the split: "
                             f"{result['ids'] == ids}", "split_parts": info}
        first = results[0]
        rec = {k_: v for k_, v in first.items() if k_ not in ("ids_range", "part_wall_seconds", "reused", "worker",
                                                                "result", "checks", "unparsed", "constant_rmse",
                                                                "collapsed", "ids_read", "seconds", "model_calls",
                                                                "sample_seeds")}
        rec.update(state="done", result=result["result"], checks=result["checks"], unparsed=result["unparsed"],
                   constant_rmse=result["constant_rmse"], collapsed=result["collapsed"],
                   ids_exactly_once=True, n_ids=len(ids),
                   seconds={"score": max(p["score_seconds"] or 0 for p in info["parts"]),
                            "score_summed_over_parts": round(sum(p["score_seconds"] or 0 for p in info["parts"]), 1)},
                   model_calls={"score": sum((results[i].get("model_calls") or {}).get("score") or 0 for i in range(k))},
                   sample_seeds={"score": sorted({s_ for i in range(k)
                                                  for s_ in (results[i].get("sample_seeds") or {}).get("score") or []})},
                   ids_read={"parts": [results[i].get("ids_read") for i in range(k)]},
                   split_parts=info, worker=[p["worker"] for p in info["parts"]])
        (folder / "record.json").write_text(json.dumps(rec, indent=1, default=str))
        return rec

    def finish_reopened(self, rows: list[dict]) -> dict:
        """Merge the reopened rows and take the winner over all rounds. A replaced winner is kept as
        ``winner_superseded/``."""
        rec = self.reopen
        expected = sum(1 for r in read_rows(self.out / "candidates.jsonl") if r["round"] < min(rec["rounds"])) \
            + sum(1 for r in read_rows(self.out / "candidates.jsonl") if r["round"] in rec["rounds"])
        if len(rows) < expected:
            return {"complete": False, "reopened": True, "reopen_state": "running", "rounds_run": len(rows)}
        all_rows = reopen_assemble(self.out, rec)
        before = rec.get("winner_before") or {}
        winner = winner_of(all_rows)
        changed = (winner or {}).get("candidate") != before.get("candidate")
        if changed and (self.out / "winner").exists():
            if (self.out / "winner_superseded").exists():
                raise SystemExit("refused: winner_superseded/ exists already")
            (self.out / "winner").rename(self.out / "winner_superseded")
        summary = self.finish(all_rows, write_winner=changed or not (self.out / "winner").exists())
        hours = None
        if not self.a.synthetic:
            from .text_search import pool_vm_hours

            started = json.loads((self.out / "reopen_clock.json").read_text())["started"]
            try:
                hours = pool_vm_hours(self.pool_job, since=started)
            except Exception as exc:   # no answer from the cloud, the hours are then added by hand
                print(f"pool VM-hours not read: {exc!r}", flush=True)
        summary.update(reopened=True, winner_changed=changed, winner_before_reopening=before,
                       rounds_ran_late=sorted(r["round"] for r in all_rows if r.get("ran_late")),
                       rounds_lost_to_reader=len(rec["rounds"]), reopened_pool_vm_hours=hours)
        summary.pop("reopen_state", None)
        (self.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        rec.update(state="done", winner_after={k: (winner or {}).get(k) for k in ("round", "candidate", "val_rmse")},
                   winner_changed=changed, pool_vm_hours=hours)
        (self.out / "reopened.json").write_text(json.dumps(rec, indent=1) + "\n")
        (self.out / REOPEN_WORK).unlink(missing_ok=True)
        return summary

    def finish(self, rows: list[dict], write_winner: bool = True) -> dict:
        winner = winner_of(rows)
        curve, best = [], None
        for r in sorted(rows, key=lambda r: r["round"]):
            if r["state"] == "done" and (best is None or r["val_rmse"] < best):
                best = r["val_rmse"]
            curve.append(best)
        failed: dict = {}
        for r in rows:
            if r["state"] != "done":
                failed[r.get("failure") or "?"] = failed.get(r.get("failure") or "?", 0) + 1
        given = next((r for r in rows if r.get("given_file")), None)
        if winner is not None and write_winner:
            dest = self.out / "winner"
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir()
            run = self.out / winner["run_folder"]
            for name in ("candidate.py", "program.json", "stored_prompt.txt", "record.json", "val_predictions.jsonl"):
                if (run / name).exists():
                    shutil.copyfile(run / name, dest / name)
        versions = {}
        for name in ("dspy", "gepa"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        summary = {"model": self.model, "complete": len(rows) >= self.a.rounds, "rounds_run": len(rows),
                   "generation_sizes": [sum(r["generation"] == g for r in rows) for g in sorted({r["generation"] for r in rows})],
                   "winner_round": winner["round"] if winner else None,
                   "winner_candidate": winner["candidate"] if winner else None,
                   "winner_val_rmse": winner["val_rmse"] if winner else None,
                   "winner_is_given": bool(winner and winner.get("given_file")),
                   "given_val_rmse": given.get("val_rmse") if given else None,
                   "best_after_each_candidate": curve, "failed_by_reason": failed,
                   "repairs": sum(r.get("repairs", 0) for r in rows), "limits": self.limits,
                   "synthetic": bool(self.a.synthetic), "versions": versions,
                   "proposer": os.environ.get("PROPOSER_NAME", "unnamed"),
                   "environment": "synthetic" if self.a.synthetic else "locked pixi environments (vlm, search) on the VMs",
                   "winner_seconds_per_image": round(winner["seconds"]["score"] / winner["val_n"], 3)
                   if winner and winner.get("seconds") else None,
                   "given_seconds_per_image": round(given["seconds"]["score"] / given["val_n"], 3)
                   if given and given.get("seconds") and given.get("seconds", {}).get("score") else None,
                   "workers": sorted({(r.get("worker"), r.get("worker_zone")) for r in rows if r.get("worker")})}
        (self.out / "summary.json").write_text(json.dumps(summary, indent=1))
        return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--job", required=True, help="model job of results/jobs/ (any name with --synthetic)")
    ap.add_argument("--out", help="default runs/<job>/program_search")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--generation-size", type=int, default=GENERATION_SIZE)
    ap.add_argument("--given", default=GIVEN_FILE, help="the given first candidate ('' for none)")
    ap.add_argument("--workers", type=int, default=4, help="VMs of the job's pool (stand-in endpoints with --synthetic); "
                                                          "1: the four candidates of a generation run one after another")
    ap.add_argument("--max-hours", type=float, default=24, help="run-time limit of each VM")
    ap.add_argument("--first-zone", type=int, default=0, help="place in the zone list where the first VM's sweep starts")
    ap.add_argument("--generations", type=int, help="stop after this many generations (the loop resumes from its files)")
    ap.add_argument("--hold-minutes", type=float, default=60,
                    help="after a complete search: keep the first VM up this long for the winner's scoring")
    ap.add_argument("--score-winner", choices=["val", "test_subset", "test"],
                    help="score the saved winner (<out>/winner) once on this split, on a VM; nothing else")
    ap.add_argument("--winner-check", help="with --score-winner on a test split: winner_check.json of the winner")
    ap.add_argument("--n", type=int, help="with --score-winner: the first n ids of the split")
    ap.add_argument("--parts", type=int, default=1, help="with --score-winner: cut the pass into this many consecutive "
                                                         "id ranges, each on its own VM of the pool at the same time")
    ap.add_argument("--trial-n", type=int, default=LIMITS["trial_n"])
    ap.add_argument("--trial-seconds", type=float, default=LIMITS["trial_seconds"])
    ap.add_argument("--optimise-seconds", type=float, default=LIMITS["optimise_seconds"])
    ap.add_argument("--score-seconds", type=float, default=LIMITS["score_seconds"])
    ap.add_argument("--val-n", type=int, default=LIMITS["val_n"])
    ap.add_argument("--reopen", action="store_true",
                    help="run the generations the reader dropped (REOPEN; results/protocol_dspy_autoresearch.md, "
                         "Revision 4) and take the winner again over all rounds; the pool's VMs are deleted after")
    ap.add_argument("--pool-job", help="the pool's VM names, galaxy-<pool-job> (-w2 ..); default ps-<job>")
    ap.add_argument("--synthetic", action="store_true", help="no GPU, model, proposer or dataset: stand-ins for all four")
    ap.add_argument("--synthetic-pool", type=int, default=60, help="program-pool galaxies of the synthetic data")
    ap.add_argument("--unparsed-share", type=float, default=0.1, help="share of synthetic galaxies answered unparseably")
    a = ap.parse_args(argv)
    if a.synthetic:   # never a real proposer
        os.environ["PROPOSER_CMD"] = f"{sys.executable} -m search.program_synthetic propose"
        os.environ.pop("PROPOSER_CMD_IMAGES", None)
        os.environ["PROPOSER_SETTING"] = "stub proposer of the synthetic mode"
        os.environ["PROPOSER_NAME"] = "stub"
        os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    search = Search(a)
    os.environ.setdefault("PROPOSER_LOG", str(search.out / "proposer_log.jsonl"))
    os.environ.setdefault("PROPOSER_SCRATCH", str(search.out / "proposer_scratch"))
    try:
        if a.reopen and not a.score_winner:
            try:
                result = search.run()
            finally:
                if not a.synthetic:
                    search.workers.delete_all()   # a new winner is read before it is scored
            print(json.dumps(result, default=str))
            return result
        result = search.score_winner(a.score_winner, a.winner_check, a.n, a.parts) if a.score_winner else search.run()
        if not a.synthetic and not a.score_winner and result.get("complete"):
            search.workers.keep_first_only()
            print(json.dumps(result), flush=True)
            time.sleep(a.hold_minutes * 60)   # the first VM stays up, then powers itself off
    finally:
        search.close()
    print(json.dumps(result))
    if a.score_winner and a.parts > 1 and result.get("state") != "done":
        print(f"SPLIT PASS NOT DONE ({a.score_winner}): {result.get('error')}", file=sys.stderr, flush=True)
        raise SystemExit(5)
    return result


if __name__ == "__main__":
    main()
