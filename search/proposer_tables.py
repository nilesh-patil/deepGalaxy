"""Tables of the CNN and the transformer file search, each run three times: the original, a repeat with the plain
proposer, and one with the DSPy-optimised proposer (``search/proposer_gepa.py``).

    python -m search.proposer_tables

Rules in ``results/protocol_dspy_autoresearch.md``. Reads ``results/`` and the test labels (``GZ2_DIR``).

``results/tables/proposer_search.csv`` has every candidate of the six searches.
``results/tables/proposer_search_comparisons.csv`` has these kinds of rows:
    ``curve``          per search: best RMSE after each candidate and failures by reason
    ``instructions``   how the proposer's instructions were optimised and which were used
    ``comparison``     paired bootstrap between the two-hour finals. Primary is optimised minus repeat on the full test
                       split with the kept weights, the rest is secondary
    ``wording``        better (worse) than the plain draws only if the optimised final beats (loses to) both of them

Repeat minus original is the only measure of the spread between two plain draws. For the CNN search those two also
differ in proposer setting (``SETTING_NOTE``).
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

from . import predictions

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")
TABLES = RESULTS / "tables"
NETWORKS = {"cnn-search": "CNN search", "tf-search": "transformer search"}
SEARCHES = (("original", ""), ("repeat, plain proposer", "-repeat"), ("DSPy-optimised proposer", "-dspy"))
FINAL = "f_bestval"   # two-hour best-validation run of each search's winner
SPLITS = {"test": "full test split", "test_subset": "test subset"}
# results/protocol_dspy_autoresearch.md, Revision 2
SETTING_NOTE = {"cnn-search": ("the two searches also differ in proposer setting: the original's candidates 1-15 were proposed "
                               "with the file-read tool (recorded as \"with file-read tool\"), the later search's under \"no tools\" "
                               "throughout, so this row is not a clean measure of the spread between two plain draws")}
STARTING_KEPT = "the starting instructions were used (no candidate above them)"
CANDIDATE_COLUMNS = ["network", "search", "job", "round", "generation", "slot", "generation_size", "proposer_setting",
                     "instructions_sha256", "family", "category", "pretrained", "input_px", "idea", "state", "val_rmse",
                     "best_val_rmse_so_far", "failure_reason", "failure", "repairs", "images_seen", "params",
                     "decided_after_test_scores_seen", "source"]
COMPARISON_COLUMNS = ["kind", "network", "search", "role", "comparison", "split", "weights", "first", "second", "first_rmse",
                      "second_rmse", "difference", "low", "high", "verdict", "n_galaxies", "best_after_each_candidate",
                      "best_of_20", "candidates", "scored", "failed_by_reason", "detail", "state",
                      "decided_after_test_scores_seen", "source"]


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def reason(row: dict) -> str:
    """Why a candidate failed, as one of four groups."""
    if row.get("state") == "done":
        return ""
    text = str(row.get("error") or "")
    if "refused by the source check" in text:
        return "refused by the source check"
    if "failed before its training run" in text:
        return "failed its trial run (repairs included)"
    if "held no file" in text or "no usable file" in text:
        return "no file in the reply"
    return "failed in its training run"


def candidate_rows() -> list[dict]:
    out = []
    for network, label in NETWORKS.items():
        for search, suffix in SEARCHES:
            job = network + suffix
            rows = sorted(read_rows(RESULTS / "jobs" / job / "candidates.jsonl"), key=lambda r: r["round"])
            best = None
            for r in rows:
                if r.get("state") == "done" and r.get("val_rmse") is not None:
                    best = r["val_rmse"] if best is None else min(best, r["val_rmse"])
                out.append({"network": label, "search": search, "job": job, "round": r["round"], "generation": r.get("generation"),
                            "slot": r.get("slot"), "generation_size": r.get("generation_size"),
                            "proposer_setting": r.get("proposer_setting"), "instructions_sha256": r.get("instructions_sha256"),
                            "family": r.get("family"), "category": r.get("category"), "pretrained": r.get("pretrained"),
                            "input_px": r.get("input_px"), "idea": r.get("idea"), "state": r.get("state"),
                            "val_rmse": r.get("val_rmse"), "best_val_rmse_so_far": best, "failure_reason": reason(r),
                            "failure": (str(r.get("error") or "")[:300] if r.get("state") != "done" else ""),
                            "repairs": r.get("repairs"), "images_seen": r.get("images_seen"), "params": r.get("params"),
                            "decided_after_test_scores_seen": "yes", "source": f"results/jobs/{job}/candidates.jsonl"})
    return out


def instructions_note(network: str) -> str:
    """Which instructions the optimised proposer of this network uses, for rows of a search that has not run."""
    rec = read_json(RESULTS / "jobs" / (network + "-dspy") / "proposer" / "record.json")
    if not rec:
        return "the instructions have not been optimised yet"
    return STARTING_KEPT if rec.get("chosen_candidate") == 0 else f"GEPA candidate {rec.get('chosen_candidate')} was used"


def curve_rows(cands: list[dict]) -> list[dict]:
    out = []
    for network, label in NETWORKS.items():
        for search, suffix in SEARCHES:
            job = network + suffix
            mine = [c for c in cands if c["job"] == job]
            base = {"kind": "curve", "network": label, "search": search, "decided_after_test_scores_seen": "yes",
                    "source": f"results/jobs/{job}/candidates.jsonl"}
            if not mine:
                out.append(dict(base, state="not run yet", detail="no candidate records of this search" + (
                    "; " + instructions_note(network) if suffix == "-dspy" else "")))
                continue
            failed: dict[str, int] = {}
            for c in mine:
                if c["failure_reason"]:
                    failed[c["failure_reason"]] = failed.get(c["failure_reason"], 0) + 1
            curve = [c["best_val_rmse_so_far"] for c in mine]
            out.append(dict(base, best_after_each_candidate=";".join("" if v is None else f"{v:.6f}" for v in curve),
                            best_of_20=min((c["val_rmse"] for c in mine if c["val_rmse"] is not None), default=None),
                            candidates=len(mine), scored=sum(c["state"] == "done" for c in mine),
                            failed_by_reason="; ".join(f"{k}: {v}" for k, v in sorted(failed.items())) or "none",
                            state="complete" if len(mine) >= 20 else f"{len(mine)} of 20 candidates"))
    return out


def instruction_rows() -> list[dict]:
    out = []
    for network, label in NETWORKS.items():
        job = network + "-dspy"
        rec = read_json(RESULTS / "jobs" / job / "proposer" / "record.json")
        base = {"kind": "instructions", "network": label, "search": "DSPy-optimised proposer",
                "decided_after_test_scores_seen": "yes", "source": f"results/jobs/{job}/proposer/record.json"}
        if not rec:
            out.append(dict(base, state="not run yet", detail="the instructions have not been optimised yet"))
            continue
        out.append(dict(base, state="done", detail=(
            (STARTING_KEPT if rec.get("chosen_candidate") == 0 else rec["instructions_used"]) + "; " +
            f"{len(rec['states'])} states (one per generation of {network}); {rec['calls_reaching_training']} metric calls reached a "
            f"training run of {rec['budget']['train_seconds']} s, {rec['gpu_hours_of_those_runs']} GPU-hours of run time"
            + (f" and {rec['trial_vm_uptime_hours']} GPU-hours of trial-VM up-time" if rec.get("trial_vm_uptime_hours") else "") + "; "
            f"{rec['metric_calls']} "
            f"metric calls in all; stopped: {rec['stopped_because']}; {rec['candidates']} GEPA candidates; mean value over the states "
            f"{rec['mean_value_starting']:.4f} for the starting instructions, {rec['mean_value_used']:.4f} for those used")))
    return out


def second_run_note(job: str) -> str | None:
    """Note for the final of a search whose first two-hour run failed and was repeated."""
    failed = ((read_json(RESULTS / "jobs" / job / "job.json") or {}).get("failed_later_runs") or {}).get(FINAL)
    if not failed:
        return None
    return (f"the final of {job} was trained a second time after a failed first run (the first run's readings all read the "
            f"final weights; kept as results/jobs/{job}/{failed['folder']}, marked failed, no test number); a rerun of a "
            "failed step, nothing chosen anew (protocol, Revision 5)")


def comparison_rows(labels) -> list[dict]:
    from .analysis import paired_bootstrap
    from vlm.score import score

    out = []
    for network, label in NETWORKS.items():
        jobs = {search: network + suffix for search, suffix in SEARCHES}
        pairs = [("primary", "DSPy-optimised proposer", "repeat, plain proposer"),
                 ("secondary", "DSPy-optimised proposer", "original"),
                 ("secondary", "repeat, plain proposer", "original")]
        verdicts = {}
        for weights in ("kept", "last"):
            for split in ("test", "test_subset"):
                for role, first, second in pairs:
                    role_here = role if (weights == "kept" and split == "test") else "secondary"
                    a, b = jobs[first], jobs[second]
                    stage = f"{FINAL}_{weights}"
                    row = {"kind": "comparison", "network": label, "role": role_here, "comparison": f"{first} minus {second}",
                           "split": SPLITS[split], "weights": weights, "first": a, "second": b,
                           "decided_after_test_scores_seen": "yes",
                           "source": f"{predictions.shown(a, stage, split)}; {predictions.shown(b, stage, split)}"}
                    absent = [j for j in (a, b) if not predictions.have(j, stage, split)]
                    notes = [SETTING_NOTE[network]] if second == "original" and network in SETTING_NOTE else []
                    notes += [n for n in (second_run_note(a), second_run_note(b)) if n]
                    if absent or labels is None:
                        why = ("no prediction file of the final of " + ", ".join(absent)) if absent else "no test labels (GZ2_DIR)"
                        if any(j.endswith("-dspy") for j in absent):
                            why += "; " + instructions_note(network)
                        row.update(state="not run yet", verdict="", detail="; ".join([why] + notes))
                        out.append(row)
                        continue
                    ids, targets, votes = labels
                    place = {g: i for i, g in enumerate(ids)}
                    rows = [place[g] for g in predictions.ids(split)]
                    t, v = targets[rows], votes[rows]
                    pa, pb = predictions.load(a, stage, split), predictions.load(b, stage, split)
                    boot = paired_bootstrap(pa, pb, t, v)
                    verdict = "better" if boot["high"] < 0 else "worse" if boot["low"] > 0 else "not told apart"
                    row.update(first_rmse=score(pa, t, v)["rmse"], second_rmse=score(pb, t, v)["rmse"], difference=boot["delta"],
                               low=boot["low"], high=boot["high"], verdict=verdict, n_galaxies=len(rows), state="done",
                               detail="; ".join(([] if notes else [
                                   "the interval covers the sampling of test galaxies only: the one measure of the spread between "
                                   "two plain draws here"] if first.startswith("repeat") else []) + notes))
                    out.append(row)
                    if weights == "kept" and split == "test" and first.startswith("DSPy"):
                        verdicts[second] = verdict
        word = {"kind": "wording", "network": label, "search": "DSPy-optimised proposer", "split": SPLITS["test"], "weights": "kept",
                "decided_after_test_scores_seen": "yes", "source": "the two comparisons of the optimised final above"}
        if len(verdicts) < 2:
            out.append(dict(word, state="not run yet", detail="both comparisons of the optimised final are needed; " + instructions_note(network)))
        else:
            v = set(verdicts.values())
            out.append(dict(word, state="done", verdict=("better than the plain draws" if v == {"better"} else
                                                         "worse than the plain draws" if v == {"worse"} else
                                                         "not told apart from a plain draw"),
                            detail="; ".join([f"against the repeat: {verdicts['repeat, plain proposer']}; against the original: "
                                              f"{verdicts['original']}"] + [n for n in [second_run_note(network + "-dspy")] if n])))
    return out


def write_csv(name: str, columns: list[str], rows: list[dict]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows([{c: r.get(c) for c in columns} for r in rows])
    print(f"wrote results/tables/{name}: {len(rows)} rows")


def main() -> int:
    from .analysis import test_labels

    cands = candidate_rows()
    write_csv("proposer_search.csv", CANDIDATE_COLUMNS, cands)
    labels = test_labels()
    if labels is not None and labels[0] != predictions.ids("test"):
        raise AssertionError("the ids of results/predictions/ids/test.npz are not the test split's ids in the labels' order")
    write_csv("proposer_search_comparisons.csv", COMPARISON_COLUMNS,
              curve_rows(cands) + instruction_rows() + comparison_rows(labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
