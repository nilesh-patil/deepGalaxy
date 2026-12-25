"""Copy the records and predictions of the LFM3-VL-2B ladder (``results/protocol_lfm3.md``) from ``runs/`` to
``results/lfm3/``, for ``search/lfm3.py``.

    python -m search.lfm3_export            copies what is there and lists what is not

    predictions/<name>.<split>.npz   (rows, 30), rows in the order of ``results/predictions/ids/<split>.npz``
    records/<group>.<split>.json     run record of the pass the array came from
    records/<name>.json              other records (training runs, the speed test)
    MANIFEST.csv                     one row per array with its source, record and hash

Values are stored as integers without loss, x 10,000 as int16 or x 1,000,000 as int32 depending on the decimals in the
file. The smallest integer of the type means the value was not read.

The model's own job (stages, searches, text route) is exported by ``search/export.py`` to ``results/jobs/lfm3-vl-2b``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from . import predictions
from .scrub_names import names_out

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")
OUT = RESULTS / "lfm3"
JOB = "lfm3-vl-2b"
MANIFEST_COLUMNS = ["file", "name", "split", "rows", "encoding", "sha256", "record", "source", "key"]
MISSING = {"e4": -32768, "e6": -2 ** 31}
DTYPE = {"e4": np.int16, "e6": np.int32}
SCALE = {"e4": 10_000.0, "e6": 1_000_000.0}
FIRST_300 = "test_first300"   # the first 300 test galaxies, read a second time
AGAIN = "_first300"           # <split>_first300: the first 300 galaxies of any split

A = JOB
V = f"{JOB}/vm_steps"
D = "d1-2b/vm"


def passes() -> list[dict]:
    """The scoring passes to look for. ``readings`` maps a key of the predictions file to the name of its array."""
    out = []

    def add(group, split, folder, readings=None, file="predictions.jsonl", record="record.json"):
        out.append({"group": group, "split": split, "folder": folder, "file": file, "record": record,
                    "readings": readings or {"pred": group}})

    # the rungs: free text (1, 2, 4), the program (3), the text route (5) and the head (6, 7)
    for rung, tag, step in (("rung1", "o", "o"), ("rung2", "d", "d"), ("rung4", "b", "b")):
        name = f"{rung}_free_text"
        add(name, "test_subset", f"{A}/test_{tag}")
        add(name, "test", f"{V}/lfm3-full-{step}/{JOB}/full_{step}/test")
        add(f"{name}_again", FIRST_300, f"{V}/lfm3-full-{step}/{JOB}/full_{step}/test_first300_again")
    for rung, step in (("rung1", "o"), ("rung2", "d"), ("rung4", "b")):   # without a repetition penalty
        name, base = f"{rung}_free_text_greedy", f"{V}/lfm3-greedy-{step}/{JOB}/greedy_{step}"
        for split in ("val", "test_subset", "test"):
            add(name, split, f"{base}/{split}")
        add(f"{name}_again", FIRST_300, f"{base}/test_first300_again")
    add("rung3_program", "val", f"{A}/program_search/winner", file="val_predictions.jsonl")
    add("rung3_program", "test_subset", f"{A}/program_search/scored_test_subset")
    add("rung3_program", "test", f"{A}/program_search/scored_test")
    for split, folder in (("val_pool", "final_val"), ("test_subset", "final_test_subset"), ("test", "final_test")):
        add("rung5_text_final", split, f"{A}/text_search/final/{folder}")
    add("rung6_head_20min", "val", f"{A}/vm/{JOB}/f/round_17", file="val_predictions.jsonl")
    add("rung6_head_20min", "test_subset", f"{A}/test_f20")
    add("rung7_head_seed0", "val", f"{A}/vm/{JOB}/f/final", file="val_predictions.jsonl")
    add("rung7_head_seed0", "test_subset", f"{A}/test_f")
    add("rung7_head_seed0", "test", f"{A}/test_f_full")
    for seed in (1, 2):
        base = f"{V}/lfm3-head-s{seed}/{JOB}/head_seed{seed}"
        add(f"rung7_head_seed{seed}", "val", f"{base}/run", file="val_predictions.jsonl")
        add(f"rung7_head_seed{seed}", "val_pool", f"{base}/val")
        add(f"rung7_head_seed{seed}", "test_subset", f"{base}/test_subset")
        add(f"rung7_head_seed{seed}", "test", f"{base}/test")
        add(f"rung7_head_seed{seed}_again", FIRST_300, f"{base}/test_first300_again")
    for seed in (0, 1, 2):   # passes with the 8 symmetries, plus the validation pool for seed 0
        base = f"{V}/lfm3-head-read{seed}/{JOB}/head_read/seed{seed}"
        if seed == 0:
            add("rung7_head_seed0", "val_pool", f"{base}/val")
            add("rung7_head_seed0_again", FIRST_300, f"{base}/test_first300_again")
        for split, folder in (("val_pool", "symmetries_val"), ("test_subset", "symmetries_test_subset"),
                              ("test", "symmetries_test")):
            add(f"rung7_head_seed{seed}_symmetries", split, f"{base}/{folder}")
    add("reasoning_on", "val", f"{V}/lfm3-reason/{JOB}/reason/val")
    add("reasoning_on", "test_subset", f"{V}/lfm3-reason/{JOB}/reason/test_subset")
    add("reasoning_on_again", "test_subset" + AGAIN, f"{V}/lfm3-reason/{JOB}/reason/test_subset_first300_again")
    for split, folder in (("val", "val"), ("test_subset", "test_subset"), ("test_subset" + AGAIN, "test_subset_first300_again")):
        add("reasoning_on_greedy" + ("_again" if split.endswith(AGAIN) else ""), split,
            f"{V}/lfm3-reason-g/{JOB}/reason_greedy/{folder}")
    # grid reading and expected values, from one pass per state and split
    for rung, step in (("rung1", "o"), ("rung2", "d"), ("rung4", "b")):
        for split in ("val", "test_subset", "test"):
            add(f"{rung}_grid_pass", split, f"{V}/lfm3-grid-{step}/{JOB}/grid_{step}/{split}",
                {"grid": f"{rung}_grid", "expected": f"{rung}_expected",
                 "expected_normalised": f"{rung}_expected_normalised"})
    # the decision model, as shipped and adapted
    for split, folder in (("val_pool", "val"), ("test_subset", "test_subset"), ("test", "test")):
        add("d4_shipped_pass", split, f"{D}/d1-ship32/d1-2b/as_shipped_f32/{folder}",
            {"api": "d4_shipped", "raw": "d4_shipped_no_temperature"})
        add("d4_shipped_mixed_precision_pass", split, f"{D}/d1-ship/d1-2b/as_shipped/{folder}",
            {"api": "d4_shipped_mixed_precision"})
        for seed in (0, 1, 2):
            base = f"{D}/d1-f{seed}/d1-2b/final_seed{seed}/score"
            add(f"d5_seed{seed}_pass", split, f"{base}/{folder}",
                {"raw": f"d5_seed{seed}", "tempered": f"d5_seed{seed}_temperature"})
            if split != "test":
                add(f"d5_seed{seed}_mixed_precision_pass", split, f"{base}/{folder}_bf16",
                    {"raw": f"d5_seed{seed}_mixed_precision"})
    return out


VM_NAME = re.compile(r"\b(?:galaxy-)?(?:ps\d?|tb)-" + re.escape(JOB) + r"(?:-w(\d+))?\b")


def scrub(text: str) -> str:
    """Remove private names. A VM of a search's pool becomes its place in the pool (``first``, ``w2``)."""
    return VM_NAME.sub(lambda m: f"w{m.group(1)}" if m.group(1) else "first", names_out(text))


ATTEMPT_FIELDS = ("round", "generation", "candidate", "based_on", "idea", "state", "failure", "val_rmse",
                  "val_constant_rmse", "val_collapsed", "val_unparsed", "eval_seconds")


def text_search_attempts() -> dict | None:
    """Rounds of both attempts of the text route's search (results/protocol_lfm3.md, Revision 6). Only the second
    counts, the first was stopped after 12 rounds."""
    out = {"protocol": "results/protocol_lfm3.md, Revision 6", "attempts": []}
    for name, folder, note in (
            ("first, stopped", "text_search_attempt1",
             "stopped after 12 scored rounds (rounds 13 to 16 had been started, none has a score): 4 had been recorded as failed at the served model's startup decoding "
             "check, which was wrong for trained states of this model; decides nothing"),
            ("second", "text_search", "the search of rung 5")):
        path = RUNS / JOB / folder / "candidates.jsonl"
        if not path.exists():
            return None
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        summary = RUNS / JOB / folder / "summary.json"
        winner = json.loads(summary.read_text()) if summary.exists() else {}
        out["attempts"].append({"attempt": name, "note": note, "complete": bool(winner.get("complete")),
                                "winner_round": winner.get("winner_round"), "winner_candidate": winner.get("winner_candidate"),
                                "rounds": [{k: r.get(k) for k in ATTEMPT_FIELDS} for r in rows]})
    return out


# step of the ladder by VM name (without its prefix); every VM has one L4
GPU_STEPS = (
    (r"lfm3-smoke", "set-up trials (environment, 64 validation galaxies, the draft engine's build); no score of the tables"),
    (re.escape(JOB) + r"(-w\d+)?", "the model's job, as every other model's: stages o and d, the 20 runs of the search, "
                                   "the 2-hour head final, stage b, with their scoring"),
    (r"lfm3-full-[odb]", "full test of the generated replies of rungs 1, 2 and 4, as run"),
    (r"lfm3-greedy-[odb]", "rungs 1, 2 and 4 again without the repetition penalty"),
    (r"lfm3-grid-[odb](-p\d+)?", "D1 and D2: the reply on the grid and the expected value, rungs 1, 2 and 4"),
    (r"ps\d?-" + re.escape(JOB) + r"(-w\d+)?", "rung 3: the program search (20 rounds) and its winner up to the full test"),
    (r"lfm3-head-s\d", "rung 7: the 2-hour head final with two more seeds, with their scoring"),
    (r"lfm3-head-read\d", "the symmetry readings of the three head finals"),
    (r"lfm3-reason(-g)?", "the reasoning-on passes"),
    (r"lfm3-diag\d*", "diagnostic passes (the decoding check, the length of the reasoning); no score of the tables"),
    (r"lfm3-draft", "D3: the draft-model speed test, with the engine's build"),
    (r"d1-ship", "D4: the decision model as shipped, mixed precision"),
    (r"d1-ship32", "D4: the decision model as shipped, float32"),
    (r"d1-c\d", "D5: the six 20-minute candidates of the adapted decision model"),
    (r"d1-f\d", "D5: the adapted decision model, three 2-hour seeds, with their scoring"),
)
# The text route reuses the same VM names in each of its steps. The first VM's starts follow TEXT_STARTS in order, any
# other VM belongs to the step whose first VM started last before it.
TEXT_POOL = re.compile(r"tb-" + re.escape(JOB) + r"(-[wp]\d+)?")
TEXT_STARTS = ("rung 5: the search, first attempt (stopped after 12 rounds)", "rung 5: the search, second attempt (20 rounds)",
               "rung 5: the 2-hour run of the winner, with its eight readings", "rung 5: prompt optimisation of the winner's program",
               "rung 5: scoring of the final, first start (validation pool and test subset kept; its full test was lost when "
               "the driving machine froze)",
               "rung 5: scoring of the final, second start (lost when the driving machine was reset)",
               "rung 5: scoring of the final, third start (full test in eight parts, the other program)")


def gpu_hours() -> dict | None:
    """Hours the VMs of each step ran, from ``runs/gpu_ledger.json``, without dates or VM names. A VM that fits no step
    raises, so that nothing is left out of the sum."""
    from datetime import datetime

    ledger = RUNS / "gpu_ledger.json"
    if not ledger.exists():
        return None
    by_vm: dict[str, list] = {}
    for entry in json.loads(ledger.read_text()).values():
        name = entry["vm"].removeprefix("galaxy-")
        if "lfm3" in name or name.startswith("d1-"):
            by_vm.setdefault(name, []).append(entry)
    steps: dict[str, dict] = {}
    order = [s for _, s in GPU_STEPS[:6]] + list(TEXT_STARTS) + [s for _, s in GPU_STEPS[6:]]
    began = {name: [datetime.fromisoformat(e["start"]) for e in entries] for name, entries in by_vm.items()}
    first_vm = sorted(began.get("tb-" + JOB, []))
    for name, entries in by_vm.items():
        for start, entry in zip(began[name], entries):
            if TEXT_POOL.fullmatch(name):
                n = sum(b <= start for b in first_vm)
                if not 1 <= n <= len(TEXT_STARTS):
                    raise SystemExit(f"a start of {name}: the text route has no step for it")
                step = TEXT_STARTS[n - 1]
            else:
                found = [s for pattern, s in GPU_STEPS if re.fullmatch(pattern, name)]
                if len(found) != 1:
                    raise SystemExit(f"{name}: {len(found)} steps fit this VM")
                step = found[0]
            row = steps.setdefault(step, {"step": step, "vms": set(), "starts": 0, "seconds": 0.0, "running": 0})
            row["vms"].add(name)
            row["starts"] += 1
            if entry.get("stop"):
                row["seconds"] += (datetime.fromisoformat(entry["stop"]) - datetime.fromisoformat(entry["start"])).total_seconds()
            else:
                row["running"] += 1
    rows = [{"step": s, "vms": len(steps[s]["vms"]), "starts": steps[s]["starts"], "hours": round(steps[s]["seconds"] / 3600, 3),
             "starts_still_running": steps[s]["running"]} for s in order if s in steps]
    running = sum(r["starts_still_running"] for r in rows)
    return {"what": "hours the VMs of each step were running, from each start to each stop, one L4 each: set-up of the VM, "
                    "caches, training and scoring together. A start that has no stop yet is counted in no sum.",
            "steps": rows, "total_hours": None if running else round(sum(r["hours"] for r in rows), 3),
            "hours_of_the_stopped_starts": round(sum(r["hours"] for r in rows), 3), "starts_still_running": running}


def other_records() -> list[tuple[str, str]]:
    """Records of other steps: (name under results/lfm3/records, file under runs/)."""
    out = [("d3_draft_speed", f"{V}/lfm3-draft/{JOB}/draft/summary.json")]
    for seed in (0, 1, 2):
        out.append((f"d5_seed{seed}_training", f"{D}/d1-f{seed}/d1-2b/final_seed{seed}/run/record.json"))
    for seed in (1, 2):
        out.append((f"rung7_head_seed{seed}_training", f"{V}/lfm3-head-s{seed}/{JOB}/head_seed{seed}/run/record.json"))
    for record in sorted((RUNS / "d1-2b" / "vm").glob("d1-c*/d1-2b/candidates/*/record.json")):
        out.append((f"d5_candidate_{record.parent.name}", str(record.relative_to(RUNS))))
    return out


def split_ids(split: str) -> list[str]:
    return predictions.ids(split[: -len(AGAIN)])[:300] if split.endswith(AGAIN) else predictions.ids(split)


def read_values(path: Path, key: str, id_list: list[str]) -> np.ndarray:
    """One reading in the order of ``id_list``, NaN where nothing was read. Raises if the ids differ."""
    by_id = {}
    with open(path) as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row["id"] in by_id:
                    raise AssertionError(f"{path}: id {row['id']} twice")
                by_id[row["id"]] = row[key]
    if set(by_id) != set(id_list) or len(by_id) != len(id_list):
        raise AssertionError(f"{path}: the ids of the file are not the ids of the split ({len(by_id)} against {len(id_list)})")
    out = np.full((len(id_list), predictions.N_ANSWERS), np.nan)
    for i, gid in enumerate(id_list):
        out[i] = [np.nan if v is None else float(v) for v in by_id[gid]]
    return out


def encode(values: np.ndarray) -> tuple[str, np.ndarray]:
    """The array as integers with 4 decimals, or 6 if 4 lose something."""
    finite = np.isfinite(values)
    for encoding in ("e4", "e6"):
        scaled = np.rint(np.where(finite, values, 0.0) * SCALE[encoding])
        back = np.where(finite, scaled / SCALE[encoding], np.nan)
        if np.array_equal(back, values, equal_nan=True):
            if scaled.min() <= MISSING[encoding] or scaled.max() > np.iinfo(DTYPE[encoding]).max:
                raise AssertionError("a value outside what the integer type holds")
            return encoding, np.where(finite, scaled, MISSING[encoding]).astype(DTYPE[encoding])
    raise AssertionError("the file's values have more than 6 decimals: they would not come back bit for bit")


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def export() -> dict:
    rows, absent = [], []
    for p in passes():
        folder = RUNS / p["folder"]
        source, record = folder / p["file"], folder / p["record"]
        if not source.exists() or not record.exists():
            absent.append(f"{p['group']}.{p['split']}")
            continue
        id_list = split_ids(p["split"])
        record_name = f"records/{p['group']}.{p['split']}.json"
        write(OUT / record_name, scrub(record.read_text()).encode())
        for key, name in p["readings"].items():
            encoding, array = encode(read_values(source, key, id_list))
            data = predictions._npz_bytes({"values": array, "encoding": np.array(encoding), "split": np.array(p["split"]),
                                           "ids_sha256": np.array(predictions.ids_sha(id_list))})
            file = f"predictions/{name}.{p['split']}.npz"
            predictions._write(OUT / file, data)
            rows.append({"file": file, "name": name, "split": p["split"], "rows": len(id_list),
                         "encoding": "value x 10,000 as int16" if encoding == "e4" else "value x 1,000,000 as int32",
                         "sha256": hashlib.sha256(data).hexdigest(), "record": record_name,
                         "source": f"runs/{p['folder']}/{p['file']}", "key": key})
    for name, relative in other_records():
        source = RUNS / relative
        if source.exists():
            write(OUT / "records" / f"{name}.json", scrub(source.read_text()).encode())
        else:
            absent.append(name)
    attempts = text_search_attempts()
    if attempts is None:
        absent.append("text_search_attempts")
    else:
        write(OUT / "records" / "text_search_attempts.json", scrub(json.dumps(attempts, indent=1) + "\n").encode())
    hours = gpu_hours()
    if hours is None:
        absent.append("gpu_hours")
    else:
        write(OUT / "records" / "gpu_hours.json", (json.dumps(hours, indent=1) + "\n").encode())
    rows.sort(key=lambda r: r["file"])
    with open(OUT / "MANIFEST.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return {"arrays": len(rows), "not_found": absent}


if __name__ == "__main__":
    print(json.dumps(export(), indent=1))
