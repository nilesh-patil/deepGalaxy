"""The open model search: every candidate is a complete Python training file.

    python -m search.code_search --job cnn-search --rounds 20 --first cnn/rungs/convnet.py cnn/rungs/densenet.py

``cnn/harness.py`` trains a file for a fixed wall-clock time on one GPU and scores it on the validation subset. A
generation has up to four candidates on the job's VMs (``search/pool.py``). The proposer sees all earlier results and
writes the generation in one reply. The best of a generation becomes the incumbent if it beats the lowest validation
RMSE so far. Files given with ``--first`` go in as they are, here the two 2018 models of this repo.

A new file must pass the source check and a short trial run first. If it fails, the proposer gets the error and may
repair it ``REPAIRS`` times. Files that still fail, or crash in the real run, are logged as failed and count as runs.

Rows go to ``runs/<job>/f/candidates.jsonl``, every version of a file to ``candidates/`` beside it. ``--arm
transformer`` runs the search over formulations for a plain transformer (``transformer/``).
"""

from __future__ import annotations

import argparse
import difflib
import importlib.metadata
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from cnn.harness import ARMS, check_source, declared
from cnn.task import BACKGROUND, OBJECTIVE

from .config_search import candidate_hash
from . import remote
from .pool import Pool
from .reflect import GIVEN, generation_setting, run_proposer
from .scrub_names import for_proposer

REPO = Path(__file__).resolve().parent.parent
REPAIRS = 2
TRIAL_SECONDS = 240
TRIAL_VAL = 16
TAGS = ("idea", "category", "family", "pretrained", "input_px", "loss")
ARM = "ladder"      # ``main`` changes this and the texts for --arm transformer
GROUP = "family"    # the proposer is shown the best file per value of this tag
CHECKED = ()        # extra record fields that the harness adds for the arm

ASK = """\
Write exactly {k} new training files. They are trained at the same time on {k} identical machines and none of
them sees the others' results, so spend them on {k} different rungs or directions (a different family, a
different loss, a different way to use the time budget), not on small variations of one idea. {left} more
candidates can be tried after these, in later generations that will see these results.

Each file must be complete and must stand on its own. Before its real run a file gets a trial run with a
{trial} s budget and {trial_val} validation images; it must get through that too (set-up and compilation
included), and a file that fails its trial can be repaired at most twice. Reply with {k} sections and nothing else, each of the form

### Candidate <n>: <one line: what this file tries and why>
Based on: <the id of the candidate above whose file you started from, or "new">
```python
<the complete file>
```
"""

REPAIR = """\
The file below was given a short trial run before its real training run ({seconds} s budget, {val} validation
images) and failed. Return the corrected complete file in one ```python block and nothing else. Keep the idea
and the declared tags; change only what is needed to make it run.

What went wrong:
{error}

The file:
```python
{source}
```
"""


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def summary_line(r: dict) -> str:
    head = (f"{r['candidate']} (generation {r['generation']}) [{r.get('family', '?')}; pretrained: {r.get('pretrained', '?')}; "
            f"{r.get('input_px', '?')} px; loss: {r.get('loss', '?')}] {r.get('idea', '')}")
    if ARM == "transformer":
        head = (f"{r['candidate']} (generation {r['generation']}) [{r.get('category', '?')}; {r.get('tokens_per_image', '?')} tokens "
                f"per image, sequence {r.get('sequence_length', '?')}; in: {r.get('formulation_input', '?')}; out: "
                f"{r.get('formulation_output', '?')}] {r.get('idea', '')}")
    if r["state"] != "done":
        return head + " -> FAILED: " + for_proposer((r.get("error") or "")[-400:]).replace("\n", " ")
    worst = sorted((r.get("rmse_per_question") or {}).items(), key=lambda kv: -kv[1])[:4]
    checks = r.get("val_checks") or {}
    return (head + f" -> validation RMSE {r['val_rmse']:.4f} ({'kept' if r['accepted'] else 'rejected'}); {r.get('params')} parameters, "
            f"{r.get('images_seen')} images at {r.get('images_per_second')} per second, first step after "
            f"{r.get('seconds_to_first_step')} s, peak GPU memory {r.get('peak_gpu_gb')} GB, training loss "
            f"{r.get('first_loss')} -> {r.get('last_loss')}, prediction {r.get('val_predict_seconds')} s, mean per-answer "
            f"correlation with the volunteers {checks.get('mean_answer_correlation')}; worst questions "
            + ", ".join(f"{q} {v:.3f}" for q, v in worst))


def prompt_for(k: int, rows: list[dict], out: Path, left: int, given: list[tuple[str, str]]) -> str:
    parts = [OBJECTIVE, BACKGROUND]
    done = [r for r in rows if r["state"] == "done"]
    if rows:
        parts.append("Every candidate so far (id, tags, idea -> result):\n" + "\n".join(summary_line(r) for r in rows))
    shown = set()
    if done:
        best = min(done, key=lambda r: r["val_rmse"])
        parts.append(f"The best file so far, candidate {best['candidate']} (validation RMSE {best['val_rmse']:.4f}):\n```python\n"
                     + (out / best["source_file"]).read_text() + "```")
        shown.add(best["candidate"])
        families = {}
        for r in sorted(done, key=lambda r: r["val_rmse"]):
            families.setdefault(r.get(GROUP), r)
        for fam, r in families.items():
            if r["candidate"] not in shown and len(shown) < 4:
                shown.add(r["candidate"])
                parts.append(f"The best file of the {GROUP} '{fam}', candidate {r['candidate']} (validation RMSE "
                             f"{r['val_rmse']:.4f}):\n```python\n" + (out / r["source_file"]).read_text() + "```")
    for name, text in given:
        parts.append(f"A file that is trained in this same generation, as given (you do not have its result yet): {name}\n"
                     f"```python\n{text}```")
    parts.append(ASK.format(k=k, left=left, trial=TRIAL_SECONDS, trial_val=TRIAL_VAL))
    return "\n\n".join(parts)


def parse_reply(reply: str) -> list[tuple[str, str, str]]:
    found = re.findall(r"###\s*Candidate\s*\d+\s*:\s*([^\n]*)\n+(?:Based on:\s*([^\n]*)\n+)?```(?:python|py)?\n(.*?)\n```",
                       reply, flags=re.S)
    return [(text.rstrip() + "\n", reason.strip(), (base or "new").strip().strip('"`')) for reason, base, text in found]


class Runner:
    """Runs the harness on a VM and reads its record back."""

    def __init__(self, job: str, val_n: int):
        self.job, self.val_n = job, val_n

    def ssh(self, vm: str, command: str, stdin: bytes | None = None, timeout: float | None = None):
        return subprocess.run([str(REPO / "cloud" / "ssh.sh"), vm, command], input=stdin, capture_output=True, timeout=timeout)

    adopt = False   # True for a generation that an earlier process had started
    notes: dict = {}

    def state_of(self, vm: str, folder: str, source: str) -> str:
        """State of a run on the VM: done, running, crashed, stopped (no record, no error), none or unknown."""
        proc = self.ssh(vm, f"cd ~/galaxy || exit 9; sha256sum {folder}/candidate.py 2>/dev/null | cut -c1-64; "
                            f"if [ -s {folder}/record.json ]; then echo STATE=done; "
                            f"elif pgrep -f '[c]nn.harness --candidate {folder}/candidate.py' > /dev/null; then echo STATE=running; "
                            f"elif grep -q Traceback {folder}/log.txt 2>/dev/null; then echo STATE=crashed; "
                            f"elif [ -e {folder}/log.txt ]; then echo STATE=stopped; else echo STATE=none; fi", timeout=120)
        text = proc.stdout.decode(errors="replace")
        if "STATE=" not in text:
            return "unknown"
        there, state = text.rsplit("STATE=", 1)
        state = state.strip()
        if state != "none" and hashlib.sha256(source.encode()).hexdigest() not in there:   # another file's folder
            if state == "running":
                return "unknown"
            self.ssh(vm, f"cd ~/galaxy && mv {folder} {folder}_other_file_$(date +%s)")
            return "none"
        return state

    def read_back(self, vm: str, folder: str) -> dict:
        proc = self.ssh(vm, f"cd ~/galaxy; cat {folder}/record.json 2>/dev/null; echo; echo LOG-TAIL; tail -n 25 {folder}/log.txt", timeout=120)
        head, _, tail = proc.stdout.decode(errors="replace").partition("LOG-TAIL")
        try:
            rec = json.loads(head[head.index("{"):])
        except ValueError:
            rec = {"state": "failed"}
        if rec.get("state") != "done":
            raise RuntimeError((rec.get("error") or "") + "\n" + tail[-2500:])
        return rec

    def harness(self, vm: str, folder: str, source: str, train_seconds: float, val_n: int) -> dict:
        if self.adopt:   # the run may already exist on the VM
            state = self.state_of(vm, folder, source)
            if state == "unknown":
                raise ConnectionError("no answer from the VM")
            note = None
            if state == "running":
                note = "was running when its driver stopped; finished on its VM and collected by the next driver"
                end = time.time() + train_seconds + 1800
                while state in ("running", "unknown") and time.time() < end:
                    time.sleep(30)
                    state = self.state_of(vm, folder, source)
            elif state in ("done", "crashed"):
                note = "ended on its VM while no driver was running; collected by the next driver"
            if state in ("done", "crashed"):
                self.notes[folder] = note
                return self.read_back(vm, folder)   # raises if the run failed
            if state == "stopped":
                self.ssh(vm, f"cd ~/galaxy && mv {folder} {folder}_interrupted")
                self.notes[folder] = "interrupted by driver loss; re-run once with the same file"
            else:
                self.notes[folder] = "proposed before the driver was lost, started after a new driver took over"
        self.ssh(vm, f"mkdir -p ~/galaxy/{folder} && cat > ~/galaxy/{folder}/candidate.py", stdin=source.encode())
        limit = int(train_seconds + 1200)
        cmd = (f"cd ~/galaxy || exit 9; (while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) > /dev/null 2>&1 & BEAT=$!; "
               f"timeout -k 30 {limit} "
               + remote.python(self.job, f"-m cnn.harness --candidate {folder}/candidate.py --out {folder} "
                                         f"--train-seconds {train_seconds} --val-n {val_n}"
                                         + (f" --arm {ARM}" if ARM != "ladder" else ""))
               + f" > {folder}/log.txt 2>&1; RC=$?; kill $BEAT; "
               f"echo HARNESS-RC=$RC; cat {folder}/record.json 2>/dev/null; echo; echo LOG-TAIL; tail -n 25 {folder}/log.txt")
        proc = self.ssh(vm, cmd, timeout=limit + 600)
        text = proc.stdout.decode(errors="replace")
        if "HARNESS-RC=" not in text:
            raise ConnectionError(proc.stderr.decode(errors="replace")[-800:] or "no answer from the VM")
        head, _, tail = text.partition("LOG-TAIL")
        try:
            rec = json.loads(head[head.index("{"):])
        except ValueError:
            rec = {"state": "failed"}
        if rec.get("state") != "done":
            raise RuntimeError((rec.get("error") or "") + "\n" + tail[-2500:])
        return rec


def gate_held() -> bool:
    """True while the file in GALAXY_GATE_FILE has an automatic question. New generations wait for it to clear."""
    path = os.environ.get("GALAXY_GATE_FILE")
    if not path:
        return False
    try:
        return "QUESTION (automatic)" in Path(path).read_text(errors="replace")
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="job name; the first VM is galaxy-<job>")
    ap.add_argument("--first", nargs="*", default=[], help="files that are candidates of the first generation as they are")
    ap.add_argument("--rounds", type=int, default=20, help="candidates in total")
    ap.add_argument("--train-seconds", type=float, default=1200)
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--max-hours", type=float, default=12)
    ap.add_argument("--arm", choices=sorted(ARMS), default="ladder",
                    help="ladder: which model (cnn/); transformer: how to pose the task for a plain transformer (transformer/)")
    ap.add_argument("--instructions", metavar="FILE", help="make each generation's request with the proposer program "
                    "(search/proposer_program.py) and these instructions instead of the plain request text; repairs unchanged")
    a = ap.parse_args()
    instructions = Path(a.instructions).read_text() if a.instructions else None
    program_note = ({"proposer_program": "search/proposer_program.py", "instructions_sha256":
                     hashlib.sha256(instructions.encode()).hexdigest()[:16]} if instructions else {})

    global ARM, GROUP, OBJECTIVE, BACKGROUND, ASK, TAGS, CHECKED
    if a.arm == "transformer":
        from transformer import task

        ARM, GROUP, OBJECTIVE, BACKGROUND, ASK = a.arm, "category", task.OBJECTIVE, task.BACKGROUND, task.ASK
        TAGS, CHECKED = TAGS + task.ROW_TAGS, task.CHECKED

    out = REPO / "runs" / a.job / "f"
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    path = out / "candidates.jsonl"
    # a VM taken over from another job needs the jax environment installed first
    prepare = remote.setup_command(a.job, "jax") if remote.uses_pixi(a.job) else None
    pool = Pool(a.job, a.pool, a.max_hours, prepare=prepare)
    runner = Runner(a.job, a.val_n)

    def log(**row):
        with open(out / "generations.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def keep(round_no: int, revision: int, text: str) -> str:
        name = f"candidates/{round_no:02d}_v{revision}_{candidate_hash(text)}.py"
        (out / name).write_text(text)
        return name

    rows = read_rows(path)
    generation = max((r["generation"] for r in rows), default=0)
    while len(rows) < a.rounds:
        generation += 1
        done = [r for r in rows if r["state"] == "done"]
        best = min(done, key=lambda r: r["val_rmse"]) if done else None
        want = min(a.pool, a.rounds - len(rows))
        started = time.time()
        gen_dir = out / f"generation_{generation:02d}"
        gen_dir.mkdir(exist_ok=True)
        plan, placed = gen_dir / "candidates.json", gen_dir / "workers.json"
        if not plan.exists() and gate_held():   # a generation that has started goes on
            idle = [m for m in pool.free() if m != a.job]
            pool.delete(idle)   # the first VM holds the job's files
            print(f"generation {generation}: held at the GPU-hour gate; {len(idle)} idle workers deleted", flush=True)
            (out / "held_at_gate.json").write_text(json.dumps({"generation": generation, "workers_deleted": len(idle)}) + "\n")
            while gate_held():
                time.sleep(300)
            print(f"generation {generation}: the gate is open again", flush=True)
            started = time.time()
        runner.adopt = plan.exists()   # restarted in the middle of a generation
        if runner.adopt and placed.exists():   # its runs were already placed, so stay on those workers
            workers = json.loads(placed.read_text())
            while True:
                gone = [w for w in workers if pool.members().get(w, ("", ""))[1] != "RUNNING"]
                spare = [w for w in pool.free() if w not in workers] if gone else []
                for w, new in zip(list(gone), spare):
                    workers[workers.index(w)] = new
                if len(spare) >= len(gone):
                    break
                time.sleep(60)
            pool.grow(want + sum(pool.reserved(n) for n in pool.members()))
        else:
            workers = pool.take(want)
        waited = round(time.time() - started)
        setting = generation_setting(gen_dir, runner.adopt)
        if runner.adopt:
            cands = [tuple(c) for c in json.loads(plan.read_text())][:len(workers)]
        else:
            ran = {r.get("given_file") for r in rows}   # given files come first, however small the generations
            given = [(name, (REPO / name).read_text()) for name in a.first if name not in ran]
            cands = [(text, f"given file {name}", f"given:{name}") for name, text in given][:len(workers)]
            given = given[:len(workers)]
            need = len(workers) - len(cands)
            tried = {r["candidate"] for r in rows} | {candidate_hash(t) for t, _, _ in cands}
            for attempt in range(2):
                if need <= 0:
                    break
                left = a.rounds - len(rows) - len(workers)
                if instructions is not None:   # same content, assembled by search/proposer_program.py
                    from .proposer_program import ask

                    reply = ask(instructions, need, rows, out, left, given, ARM)
                else:
                    reply = run_proposer(prompt_for(need, rows, out, left, given), timeout=2400, retries=2)
                for text, reason, base in parse_reply(reply):
                    if candidate_hash(text) not in tried and need > 0:
                        tried.add(candidate_hash(text))
                        cands.append((text, reason, base))
                        need -= 1
            plan.write_text(json.dumps(cands, indent=1))
        proposer_seconds = round(time.time() - started - waited)
        workers = workers[:len(cands)]
        placed.write_text(json.dumps(workers))
        seen = [r["candidate"] for r in rows]
        by_id = {r["candidate"]: r for r in rows}
        new_rows: list[dict | None] = [None] * len(cands)

        def run_slot(slot: int):
            text, reason, base = cands[slot]
            worker, round_no = workers[slot], len(rows) + slot + 1
            saved = gen_dir / f"slot_{slot + 1}.json"
            if saved.exists():
                new_rows[slot] = json.loads(saved.read_text())
                return
            row = {"round": round_no, "generation": generation, "slot": slot + 1, "generation_size": len(cands),
                   "worker": f"galaxy-{worker}", "worker_reused_from": pool.reused_from(worker), "seen": seen, "parent": best["candidate"] if best else None,
                   "based_on": base, "reason": reason, "revisions": [],
                   "proposer_setting": GIVEN if str(base).startswith("given:") else setting,
                   **({} if str(base).startswith("given:") else program_note)}
            note = gen_dir / f"slot_{slot + 1}_note.txt"   # hand-written reason why a slot was run again,
            if note.exists():                               # when the file was not at fault
                row["infrastructure_note"] = note.read_text().strip()
            if base.startswith("given:"):   # files of this repo skip the trial run
                row["given_file"], base = base[6:], "given"
                row["based_on"] = "given"
            start = time.time()
            folder = f"runs/{a.job}/f/round_{round_no:02d}"
            try:
                # source check and trial run, with repairs by the proposer
                for revision in range(REPAIRS + 1):
                    name = keep(round_no, revision, text)
                    problems = check_source(text, ARM)
                    try:
                        if problems:
                            raise RuntimeError("refused by the source check: " + "; ".join(problems))
                        if base != "given":
                            runner.harness(worker, f"{folder}/trial_v{revision}", text, TRIAL_SECONDS, TRIAL_VAL)
                        break
                    except ConnectionError:
                        raise
                    except RuntimeError as exc:
                        row["revisions"].append({"file": name, "error": str(exc)[-1500:]})
                        if revision == REPAIRS or base == "given":
                            raise RuntimeError(f"failed before its training run ({revision} repairs): {str(exc)[-1200:]}")
                        fixed = re.findall(r"```(?:python|py)?\n(.*?)\n```", run_proposer(
                            BACKGROUND + "\n\n" + REPAIR.format(seconds=TRIAL_SECONDS, val=TRIAL_VAL, error=for_proposer(str(exc)[-2500:]), source=text),
                            timeout=1200, retries=2), flags=re.S)
                        if not fixed:
                            raise RuntimeError(f"failed before its training run and the repair reply held no file: {str(exc)[-800:]}")
                        text = max(fixed, key=len).rstrip() + "\n"
                parent_row = by_id.get(base) or best
                parent_text = (out / parent_row["source_file"]).read_text() if parent_row else ""
                row.update(candidate=candidate_hash(text), source_file=name, repairs=len(row["revisions"]),
                           diff_against=parent_row["candidate"] if parent_row else None,
                           diff_vs_parent="".join(difflib.unified_diff(parent_text.splitlines(True), text.splitlines(True),
                                                                       "parent", "candidate", n=2)) if parent_row else "",
                           **declared(text, ARM))
                try:
                    rec = runner.harness(worker, folder, text, a.train_seconds, a.val_n)
                except ConnectionError:   # a lost connection is no fault of the file, so try once more
                    row["connection_retries"] = 1
                    time.sleep(60)
                    rec = runner.harness(worker, folder, text, a.train_seconds, a.val_n)
                val = rec["val"]
                row.update({k: rec[k] for k in TAGS + CHECKED if rec.get(k) is not None})
                row.update(state="done", params=rec.get("params"), steps=rec.get("steps"), images_seen=rec.get("images_seen"),
                           images_per_second=rec.get("images_per_second"), seconds_to_first_step=rec.get("seconds_to_first_step"),
                           jit_inside_budget=rec.get("jit_inside_budget"), train_seconds=rec.get("train_seconds"),
                           peak_gpu_gb=rec.get("peak_gpu_gb", rec.get("peak_gpu_gb_reserved")),
                           first_loss=rec.get("first_loss"), last_loss=rec.get("last_loss"),
                           val_rmse=float(val["rmse"]), rmse_per_question=val["rmse_per_question"],
                           val_checks=rec.get("val_checks"), val_predict_seconds=rec.get("val_predict_seconds"),
                           ids_read=rec.get("ids_read"), best_rmse_before=best["val_rmse"] if best else None)
            except Exception as exc:
                row.setdefault("candidate", candidate_hash(text))
                row.setdefault("source_file", keep(round_no, len(row["revisions"]), text))
                for k, v in declared(text, ARM).items():
                    row.setdefault(k, v)
                row.update(state="failed", error=str(exc)[-1500:], val_rmse=None)
            lost = {k[len(folder):].strip("/") or "training run": v for k, v in runner.notes.items() if k.startswith(folder)}
            if lost:
                row["driver_loss"] = lost
            row.update(accepted=False, repairs=len(row["revisions"]), eval_seconds=round(time.time() - start, 1))
            saved.write_text(json.dumps(row))
            new_rows[slot] = row

        threads = [threading.Thread(target=run_slot, args=(i,)) for i in range(len(cands))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        scored = [r for r in new_rows if r["state"] == "done"]
        if scored:
            top = min(scored, key=lambda r: r["val_rmse"])
            top["accepted"] = best is None or top["val_rmse"] < best["val_rmse"]
            if top["accepted"]:
                (out / "best.py").write_text((out / top["source_file"]).read_text())
        with open(path, "a") as fh:
            for r in new_rows:
                fh.write(json.dumps(r) + "\n")
        rows = read_rows(path)
        log(generation=generation, size=len(cands), wanted=want, workers=[f"galaxy-{w}" for w in workers],
            rounds=[r["round"] for r in new_rows], seconds_waiting_for_workers=waited, proposer_seconds=proposer_seconds,
            seconds=round(time.time() - started), best_of_generation=min((r["val_rmse"] for r in scored), default=None),
            new_incumbent=any(r["accepted"] for r in new_rows))
        if not cands:
            raise RuntimeError("the proposer returned no usable file")

    done = [r for r in rows if r["state"] == "done"]
    best = min(done, key=lambda r: r["val_rmse"]) if done else None
    pool.close()
    summary = {"complete": True, "rounds_run": len(rows), "best_val_rmse": best["val_rmse"] if best else None,
               "best_candidate": best["candidate"] if best else None, "best_round": best["round"] if best else None,
               "generation_sizes": [sum(r["generation"] == g for r in rows) for g in sorted({r["generation"] for r in rows})],
               "repairs_before_training": sum(r.get("repairs", len(r.get("revisions", []))) for r in rows),
               "versions": {"gepa": importlib.metadata.version("gepa")},
               "proposer": os.environ.get("PROPOSER_NAME", "unnamed"), **program_note}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
