"""Tables of the program searches (variants A and B of ``results/protocol_dspy_autoresearch.md``), built from
``results/jobs/<job>/program_search/`` and ``text_search/``.

    python -m search.program_tables

    program_search.csv           one row per candidate
    program_search_winners.csv   one row per search: the winner, its marks and the best candidate without a mark
    text_search_final.csv        the steps after each variant-B search: 2-hour readings, GEPA, passes of the final

The winner has the lowest RMSE on the 300 validation galaxies, whatever its marks. "collapsed to a constant" means that
this RMSE is within 0.002 of that of a constant answer, the mean of its own predictions. "identical to the given
program" comes from ``winner_check.json``, a manual reading of the winner's file. If a reopened search changed the
winner, the earlier one keeps its row, marked superseded.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")
COLUMNS = ["variant", "job", "model", "round", "generation", "slot", "candidate", "given", "winner", "idea", "based_on",
           "has_optimise", "optimisers", "state", "failure", "val_n", "val_rmse", "val_unparsed", "val_constant_rmse",
           "val_collapsed", "val_share_identical", "program_same_as_given", "winner_mark", "check_repairs", "trial_repairs", "optimise_seconds", "optimise_stopped_at_limit",
           "program_scored", "score_seconds", "seconds_per_image", "model_calls_score", "model_calls_optimise",
           "proposer_calls", "proposer_calls_refused", "worker", "worker_zone", "placement", "proposer_setting",
           "train_pairs", "train_steps", "train_seconds", "train_last_loss", "config", "failure_note",
           "outside_the_search", "ran_late", "note", "read_by", "read_from"]
LOST_MARK = ("the row as first logged: the harness's reader had dropped the reply's file, nothing ran; not a candidate "
             "(the round ran late, see its row with ran_late)")


WINNER_COLUMNS = ["variant", "job", "model", "candidates", "scored", "failed", "winner_round", "winner_candidate",
                  "winner_val_rmse", "given_val_rmse", "winner_val_constant_rmse", "winner_val_collapsed",
                  "winner_val_share_identical", "winner_program_same_as_given", "winner_mark", "winner_check",
                  "winner_model_calls_per_galaxy", "winner_seconds_per_image", "best_not_collapsed_round",
                  "best_not_collapsed_candidate", "best_not_collapsed_val_rmse", "best_not_collapsed_is_given",
                  "best_not_collapsed_note", "search_reopened", "rounds_ran_late", "winner_changed_by_late_rounds",
                  "winner_before_reopening_round", "winner_before_reopening_candidate",
                  "winner_before_reopening_val_rmse", "reopened_note", "kept_reading", "kept_reading_rmse_second_300",
                  "kept_reading_constant_rmse", "kept_reading_collapsed", "best_not_collapsed_reading",
                  "best_not_collapsed_reading_rmse_second_300", "kept_reading_note", "final_program", "final_passes"]
FINAL_COLUMNS = ["job", "model", "step", "program", "split", "galaxies", "state", "rmse", "constant_rmse", "collapsed",
                 "unparsed", "kept", "note", "source"]
SECOND_300 = "second 300"   # ids 301-600 of vlm/splits/val_ids.txt, for the 2-hour readings and GEPA
SUPERSEDED_NOTE = ("superseded: the winner before the search was reopened; the late rounds gave another winner, which "
                   "stands in the winner column")
KEPT_COLLAPSED_NOTE = ("the kept reading is collapsed to a constant (its RMSE on the second 300 within 0.002 of its own "
                       "constant-answer RMSE); the best reading that is not collapsed stands beside it as information: the "
                       "kept reading stays the kept one by the rule (lowest RMSE)")
SAME_TWICE_NOTE = ("the same program as the final scored twice: GEPA changed no instruction and the two programs' files "
                   "are the same bytes; this final was planned before such a pass was skipped")
SAME_PLANNED_NOTE = ("the same program as the final: GEPA changed no instruction and the two programs' files are the "
                     "same bytes; planned before such a pass was skipped, so it is to be scored twice")
OTHER_NOTE = ("the program not kept ({program}), scored on the val pool only; the test splits are scored with the "
              "final's program alone")
SKIPPED_NOTE = "skipped: the other program is the same program as the final (GEPA changed no instruction), so it is not scored twice"
REOPENED_NOTE = ("the harness's reader had dropped these rounds' files; they ran late after the search was reopened and "
                 "are candidates like the others (protocol, Revision 4); the reopening was decided after test scores of "
                 "other rows had been seen")
COLLAPSED_MARK = "collapsed to a constant"
GIVEN_MARK = "identical to the given program"
BESIDE_NOTE = "on the 300 only; information, not a replacement: the winner stays the winner"


def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return ";".join(str(v) for v in value)
    return str(value)


def saved_program(folder: Path, rnd) -> str | None:
    """Instructions and examples of a round's program as text, equal for equal programs."""
    path = folder / f"round_{int(rnd):02d}" / "run" / "program.json" if rnd is not None else None
    if path is None or not path.exists():
        return None
    state = json.loads(path.read_text())
    if isinstance(state, dict):
        state.pop("metadata", None)
    return json.dumps(state, sort_keys=True)


def run_record(folder: Path, rnd) -> dict:
    path = folder / f"round_{int(rnd):02d}" / "run" / "record.json" if rnd is not None else None
    return json.loads(path.read_text()) if path is not None and path.exists() else {}


def check_of(folder: Path, variant: str) -> dict:
    """The manual reading of the winner's file (variant A only)."""
    path = folder / "winner_check.json"
    return json.loads(path.read_text()) if variant == "A" and path.exists() else {}


def mark_of(row: dict, check: dict) -> str:
    """The marks of a winner, joined with "; "."""
    marks = []
    if row.get("val_collapsed"):
        marks.append(COLLAPSED_MARK + (": one answer for every galaxy" if row.get("val_share_identical") == 1.0
                                       else (" by the protocol's mark (RMSE within 0.002 of the RMSE of the constant equal to the per-answer mean of its "
                                             "own predictions)")))
    if check.get("identical_to_given") and check.get("candidate") == row.get("candidate"):
        marks.append(GIVEN_MARK)
    return "; ".join(marks)


def rows_of(job_dir: Path, variant: str = "A") -> list[dict]:
    folder = job_dir / ("program_search" if variant == "A" else "text_search")
    path = folder / "candidates.jsonl"
    if not path.exists():
        return []
    summary = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    model = summary.get("model", "")
    check = check_of(folder, variant)
    given_program = None
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        seconds = r.get("seconds") or {}
        calls = r.get("model_calls") or {}
        opt = r.get("optimise") or {}
        train = r.get("training") or {}
        config = r.get("config")
        program = saved_program(folder, r.get("round")) if r.get("state") == "done" else None
        if r.get("given_file") and given_program is None:
            given_program = program
        share = (run_record(folder, r.get("round")).get("val_checks") or {}).get("share_identical") if r.get("state") == "done" else None
        out.append({
            "variant": variant, "job": job_dir.name, "model": model, "round": r.get("round"), "generation": r.get("generation"),
            "slot": r.get("slot"), "candidate": r.get("candidate"), "given": bool(r.get("given_file")),
            "winner": r.get("round") == summary.get("winner_round") and summary.get("winner_round") is not None,
            "idea": r.get("idea"), "based_on": r.get("based_on"), "has_optimise": r.get("has_optimise"),
            "optimisers": r.get("optimisers"), "state": r.get("state"), "failure": r.get("failure"),
            "val_n": r.get("val_n"), "val_rmse": r.get("val_rmse"), "val_unparsed": r.get("val_unparsed"),
            "val_constant_rmse": r.get("val_constant_rmse"), "val_collapsed": r.get("val_collapsed"),
            "val_share_identical": share, "_program": program, "winner_mark": None,
            "check_repairs": r.get("check_repairs"), "trial_repairs": r.get("trial_repairs"),
            "optimise_seconds": seconds.get("optimise"), "optimise_stopped_at_limit": opt.get("stopped_at_limit"),
            "program_scored": opt.get("program_scored"), "score_seconds": seconds.get("score"),
            "seconds_per_image": round(seconds["score"] / r["val_n"], 4)
            if r.get("state") == "done" and seconds.get("score") and r.get("val_n") else None,
            "model_calls_score": calls.get("score"), "model_calls_optimise": calls.get("optimise"),
            "proposer_calls": r.get("gate_calls"), "proposer_calls_refused": r.get("gate_refused"),
            "worker": r.get("worker"), "worker_zone": r.get("worker_zone"), "placement": r.get("placement"),
            "proposer_setting": r.get("proposer_setting"),
            "train_pairs": train.get("pairs"), "train_steps": train.get("steps"),
            "train_seconds": train.get("train_seconds"), "train_last_loss": train.get("last_loss"),
            "config": json.dumps(config, sort_keys=True) if config else None,
            "failure_note": r.get("failure_note"), "outside_the_search": None,
            "ran_late": r.get("ran_late"), "note": r.get("note"), "read_by": r.get("read_by"),
            "read_from": r.get("read_from"),
        })
    before = (summary.get("winner_before_reopening") or {}) if summary.get("reopened") else {}
    for row in out:
        program = row.pop("_program")
        row["program_same_as_given"] = None if program is None or given_program is None else program == given_program
        if row["winner"]:
            row["winner_mark"] = mark_of(row, check)
        elif before.get("candidate") and row["candidate"] == before["candidate"] and row["round"] == before.get("round"):
            row["note"] = "; ".join(x for x in (row["note"], SUPERSEDED_NOTE) if x)
    return out


def winner_row(rows: list[dict], job_dir: Path, variant: str) -> dict | None:
    """One row of program_search_winners.csv, from the search's rows in program_search.csv."""
    winner = next((r for r in rows if r["winner"]), None)
    if winner is None:
        return None
    folder = job_dir / ("program_search" if variant == "A" else "text_search")
    check = check_of(folder, variant)
    given = next((r for r in rows if r["given"]), {})
    calls, n = winner.get("model_calls_score"), winner.get("val_n")
    out = {"variant": variant, "job": winner["job"], "model": winner["model"], "candidates": len(rows),
           "scored": sum(r["state"] == "done" for r in rows), "failed": sum(r["state"] == "failed" for r in rows),
           "winner_round": winner["round"], "winner_candidate": winner["candidate"], "winner_val_rmse": winner["val_rmse"],
           "given_val_rmse": given.get("val_rmse"), "winner_val_constant_rmse": winner["val_constant_rmse"],
           "winner_val_collapsed": winner["val_collapsed"], "winner_val_share_identical": winner["val_share_identical"],
           "winner_program_same_as_given": winner["program_same_as_given"], "winner_mark": winner["winner_mark"],
           "winner_check": ("passed" if check.get("passed") else "not passed") if check.get("candidate") == winner["candidate"]
           else ("" if variant != "A" else "not read yet"),
           "winner_model_calls_per_galaxy": round(calls / n, 2) if calls and n else None,
           "winner_seconds_per_image": winner["seconds_per_image"]}
    if winner["winner_mark"]:
        again = GIVEN_MARK in winner["winner_mark"]
        others = [r for r in rows if r["state"] == "done" and not r["winner"] and r["val_rmse"] is not None
                  and not r["val_collapsed"] and not (again and (r["given"] or r["program_same_as_given"]))]
        if others:
            best = min(others, key=lambda r: (r["val_rmse"], r["round"]))
            out.update({"best_not_collapsed_round": best["round"], "best_not_collapsed_candidate": best["candidate"],
                        "best_not_collapsed_val_rmse": best["val_rmse"], "best_not_collapsed_is_given": best["given"],
                        "best_not_collapsed_note": BESIDE_NOTE})
        else:
            out["best_not_collapsed_note"] = "no other scored candidate is free of the marks"
    try:   # "reopened" is noted in the search's summary
        summary = json.loads((folder / "summary.json").read_text())
    except (OSError, ValueError):
        summary = {}
    if summary.get("reopened"):
        before = summary.get("winner_before_reopening") or {}
        out.update({"search_reopened": True, "rounds_ran_late": " ".join(str(r) for r in summary.get("rounds_ran_late", [])),
                    "winner_changed_by_late_rounds": bool(summary.get("winner_changed")),
                    "winner_before_reopening_round": before.get("round"),
                    "winner_before_reopening_candidate": before.get("candidate"),
                    "winner_before_reopening_val_rmse": before.get("val_rmse"), "reopened_note": REOPENED_NOTE})
    if variant == "B":
        out.update(kept_reading_columns(folder))
    return out


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def kept_reading_columns(folder: Path) -> dict:
    """Variant B after its search: the kept reading and its mark, and the passes of the final."""
    two = read(folder / "two_hour" / "result.json")
    out = {}
    readings = [r for r in two.get("readings_scored") or [] if r.get("state") == "done"]
    kept = next((r for r in readings if r.get("reading") == two.get("kept_reading")), None)
    if kept:
        out.update({"kept_reading": kept["reading"], "kept_reading_rmse_second_300": kept.get("rmse"),
                    "kept_reading_constant_rmse": kept.get("constant_rmse"), "kept_reading_collapsed": kept.get("collapsed")})
        if kept.get("collapsed"):
            others = [r for r in readings if not r.get("collapsed") and r.get("rmse") is not None]
            if others:
                best = min(others, key=lambda r: (r["rmse"], r["reading"]))
                out.update({"best_not_collapsed_reading": best["reading"],
                            "best_not_collapsed_reading_rmse_second_300": best["rmse"], "kept_reading_note": KEPT_COLLAPSED_NOTE})
            else:
                out["kept_reading_note"] = "the kept reading is collapsed to a constant, and so is every other reading"
    out["final_program"] = read(folder / "gepa" / "result.json").get("final_program")
    passes = [f"{r['step'].removeprefix('final: ')} {r['state']}"
              + (" (the same program as the final, scored twice)" if (r["note"] or "").startswith(SAME_TWICE_NOTE) else "")
              for r in final_rows(folder.parent) if r["step"].startswith("final: ")]
    accepted = accepted_note(read(folder / "final" / "expected_gpu_hours.json"),
                             read(folder / "final" / "expected_full_test_measured.json"))
    out["final_passes"] = "; ".join(passes + ([accepted] if accepted and passes else [])) or None
    return out


def accepted_note(plan: dict, measured: dict) -> str:
    """Note for a final whose full test was accepted above the GPU-hour limit, with planned and measured hours."""
    acc = plan.get("accepted_over_the_guard")
    if not acc:
        return ""
    got = measured.get("expected_full_test_gpu_hours_measured")
    return (f"full-test pass accepted over the guard of {plan.get('guard_gpu_hours', 25.0)} GPU-hours (up to "
            f"{acc.get('up_to_gpu_hours')}): planned {plan.get('expected_full_test_gpu_hours')}, measured "
            f"{got if got is not None else 'not yet'}")


CONSTANT_WITHIN = 0.002   # the margin of the collapse mark in results/protocol_dspy_autoresearch.md
FINAL_CONSTANT = {"final_test_subset": ("test_t.json", ("constant_rmse",), ("checks", "rmse_constant")),
                  "final_test": ("test_t_full_checks.json", ("rmse_constant",))}


def final_constant(job_dir: Path, key: str) -> float | None:
    """Constant-answer RMSE of a final pass, from the exported records (a full-test record joined from parts may have
    none). None for validation-pool passes, whose records are not exported."""
    if key not in FINAL_CONSTANT:
        return None
    name, *paths = FINAL_CONSTANT[key]
    rec = read(job_dir / "records" / name)
    for path in paths:
        v = rec
        for k in path:
            v = v.get(k) if isinstance(v, dict) else None
        if v is not None:
            return float(v)
    return None


def same_program(folder: Path, gepa: dict) -> bool:
    """GEPA changed no instruction, and the files before and after it are identical."""
    if not gepa.get("no_instruction_changed"):
        return False
    files = [(folder / "winner" / n, folder / "gepa" / n) for n in ("candidate.py", "program.json")]
    return all(a.is_file() and b.is_file() and a.read_bytes() == b.read_bytes() for a, b in files)


def final_rows(job_dir: Path) -> list[dict]:
    """Rows of text_search_final.csv for one job."""
    folder = job_dir / "text_search"
    two = read(folder / "two_hour" / "result.json")
    if not two:
        return []
    model = read(folder / "summary.json").get("model", "")
    rel = f"results/jobs/{job_dir.name}/text_search"
    rows = []
    for r in two.get("readings_scored") or []:
        kept = r.get("reading") == two.get("kept_reading")
        note = KEPT_COLLAPSED_NOTE if kept and r.get("collapsed") else ""
        rows.append({"step": f"2-hour run: reading {r.get('reading')}", "program": "the search's winner",
                     "split": SECOND_300, "galaxies": r.get("n"), "state": r.get("state"), "rmse": r.get("rmse"),
                     "constant_rmse": r.get("constant_rmse"), "collapsed": r.get("collapsed"), "unparsed": r.get("unparsed"),
                     "kept": kept, "note": note, "source": f"{rel}/two_hour/result.json"})
    gepa = read(folder / "gepa" / "result.json")
    for which in ("before", "after"):
        if f"{which}_rmse_second_300" in gepa:
            rows.append({"step": f"GEPA: {which}", "program": f"{which} GEPA", "split": SECOND_300,
                         "state": "done", "rmse": gepa[f"{which}_rmse_second_300"],
                         "kept": gepa.get("final_program") == f"{which} GEPA",
                         "note": "; ".join(x for x in ((gepa.get("before_is") or "") if which == "before" else "",
                                                       "GEPA changed no instruction" if gepa.get("no_instruction_changed") else "") if x),
                         "source": f"{rel}/gepa/result.json"})
    plan = read(folder / "final" / "expected_gpu_hours.json")
    result = read(folder / "final" / "result.json")
    if not plan and result:
        plan = result.get("expected") or {}
    runs, final = result.get("runs") or {}, plan.get("final_program")
    stopped = result.get("stopped_before_full_test") or {}
    accepted = accepted_note(plan, read(folder / "final" / "expected_full_test_measured.json"))
    for run in plan.get("runs") or []:
        key = f"{'final' if run['program'] == final else 'other'}_{run['split']}"
        got = runs.get(key) or {}
        state, note = got.get("state") or "not done yet", got.get("error") or ""
        if not got and run["split"] == "test" and stopped:
            state, note = "stopped before the full test", "; ".join(stopped.get("reasons") or [])
        if accepted:
            note = "; ".join(x for x in (note, accepted) if x)
        if key.startswith("other_") and same_program(folder, gepa):
            same = SAME_TWICE_NOTE if state == "done" else SAME_PLANNED_NOTE
            note = "; ".join(x for x in (same, note) if x)
        elif key.startswith("other_"):
            note = "; ".join(x for x in (OTHER_NOTE.format(program=run["program"]), note) if x)
        starts = read(folder / "final" / "final_test_starts.json") if key == "final_test" else {}
        if starts.get("note"):   # the full test took more than one start
            note = "; ".join(x for x in (note, f"{starts['note']} ({rel}/final/final_test_starts.json)") if x)
        const = final_constant(job_dir, key) if got.get("state") == "done" else None
        rows.append({"step": f"final: {key}", "program": run["program"], "split": run["split"],
                     "galaxies": got.get("n") or run.get("n"), "state": state, "rmse": got.get("rmse"),
                     "constant_rmse": const, "collapsed": None if const is None or got.get("rmse") is None else
                     abs(got["rmse"] - const) <= CONSTANT_WITHIN,
                     "unparsed": got.get("unparsed"), "kept": run["program"] == final, "note": note,
                     "source": f"{rel}/final/result.json" if got else f"{rel}/final/expected_gpu_hours.json"})
    for run in plan.get("skipped_runs") or []:
        key = f"other_{run['split']}"
        rows.append({"step": f"final: {key}", "program": run.get("program"), "split": run["split"],
                     "galaxies": run.get("n"), "state": "skipped", "kept": False, "note": SKIPPED_NOTE,
                     "source": f"{rel}/final/expected_gpu_hours.json"})
    return [dict(dict.fromkeys(FINAL_COLUMNS), job=job_dir.name, model=model, **r) for r in rows]


def winners(results: Path = RESULTS) -> list[dict]:
    out = []
    for job_dir in sorted((results / "jobs").iterdir()) if (results / "jobs").exists() else []:
        for variant in ("A", "B"):
            row = winner_row(rows_of(job_dir, variant), job_dir, variant)
            if row:
                out.append(row)
    return sorted(out, key=lambda r: (r["variant"], r["job"]))


def lost_rows(job_dir: Path, variant: str) -> list[dict]:
    """Rounds logged as "no file from the proposer" because the reader dropped the reply's files, and run later. Shown
    as logged, not counted as candidates."""
    folder = job_dir / ("program_search" if variant == "A" else "text_search")
    path = folder / "rounds_lost_to_reader.jsonl"
    if not path.exists():
        return []
    summary = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        row = dict.fromkeys(COLUMNS)
        row.update({"variant": variant, "job": job_dir.name, "model": summary.get("model", ""), "round": r.get("round"),
                    "generation": r.get("generation"), "slot": r.get("slot"), "given": False, "winner": False,
                    "state": r.get("state"), "failure": r.get("failure"), "worker": r.get("worker"),
                    "worker_zone": r.get("worker_zone"), "proposer_setting": r.get("proposer_setting"),
                    "failure_note": r.get("failure_note"), "outside_the_search": LOST_MARK})
        out.append(row)
    return out


def extra_rows(job_dir: Path) -> list[dict]:
    """The given candidate run once more beside a text-route search. It cannot win and is not counted."""
    path = job_dir / "text_search" / "given_again" / "result.json"
    if not path.exists():
        return []
    r = json.loads(path.read_text())
    summary_path = job_dir / "text_search" / "summary.json"
    model = json.loads(summary_path.read_text()).get("model", "") if summary_path.exists() else ""
    seconds, calls, train = r.get("seconds") or {}, r.get("model_calls") or {}, r.get("training") or {}
    row = dict.fromkeys(COLUMNS)
    row.update({
        "variant": "B", "job": job_dir.name, "model": model, "candidate": r.get("candidate"), "given": True,
        "winner": False, "based_on": "given", "state": r.get("state"), "failure": r.get("failure"),
        "val_n": r.get("val_n"), "val_rmse": r.get("val_rmse"), "val_unparsed": r.get("val_unparsed"),
        "val_constant_rmse": r.get("val_constant_rmse"), "val_collapsed": r.get("val_collapsed"),
        "val_share_identical": (r.get("val_checks") or {}).get("share_identical"),
        "score_seconds": seconds.get("score"), "model_calls_score": calls.get("score"),
        "seconds_per_image": round(seconds["score"] / r["val_n"], 4)
        if r.get("state") == "done" and seconds.get("score") and r.get("val_n") else None,
        "proposer_setting": "given, not proposed", "train_pairs": train.get("pairs"), "train_steps": train.get("steps"),
        "train_seconds": train.get("train_seconds"), "train_last_loss": train.get("last_loss"),
        "config": json.dumps(r["config"], sort_keys=True) if r.get("config") else None,
        "outside_the_search": r.get("information") or "information only, outside the search's candidates, not eligible to win",
    })
    return [row]


def build(results: Path = RESULTS) -> Path:
    rows = []
    for job_dir in sorted((results / "jobs").iterdir()) if (results / "jobs").exists() else []:
        rows += (rows_of(job_dir, "A") + rows_of(job_dir, "B") + extra_rows(job_dir)
                 + lost_rows(job_dir, "A") + lost_rows(job_dir, "B"))
    rows.sort(key=lambda r: (r["variant"], r["job"], bool(r["outside_the_search"]), r["round"] or 0))
    target = results / "tables" / "program_search.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([cell(r[c]) for c in COLUMNS])
    with open(results / "tables" / "program_search_winners.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(WINNER_COLUMNS)
        for r in winners(results):
            w.writerow([cell(r.get(c)) for c in WINNER_COLUMNS])
    with open(results / "tables" / "text_search_final.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(FINAL_COLUMNS)
        for job_dir in sorted((results / "jobs").iterdir()) if (results / "jobs").exists() else []:
            for r in final_rows(job_dir):
                w.writerow([cell(r.get(c)) for c in FINAL_COLUMNS])
    return target


def main():
    print(build())


if __name__ == "__main__":
    main()
