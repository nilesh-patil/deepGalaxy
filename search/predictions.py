"""The prediction arrays behind the tables, kept in ``results/predictions/``.

    python -m search.predictions            copy the arrays the tables need from runs/
    python -m search.predictions list       print the manifest

The tables read them through ``load``, so they can be rebuilt without a GPU. Only ``export`` opens ``runs/``, the
working files of the machine that ran the jobs.

MANIFEST.csv                 one row per array: job, stage, split, encoding, sha256, source file
NOT_KEPT.csv                 what was looked for and not found, and why
ids/<split>.npz              the galaxy ids the arrays of a split are aligned to
<job>/<stage>.<split>.npz    one (rows, 30) array, the answers in the scorer's order
search_candidates/           <job>/<variant>/round_<NN>.val.npz and a MANIFEST.csv, the scored candidates of the program
                             searches (variant A is program_search, B is text_search)

``val_pool`` is the validation pool of 2,000 galaxies and ``val`` its first 300. ``test_subset`` has 2,000 galaxies,
``test`` is the whole test split sorted by id. Later runs have the stages ``<stage>_kept`` (the weights with the
lowest RMSE on the validation pool) and ``<stage>_last``. ``p`` is the winning program of variant A, ``t`` the final
of B.

Keys of a prediction file:

``pred_bytes``         float32 values as the run saved them
``pred_e4_bytes``      int16, the value times 10,000 and -32768 for no number, for runs that wrote text with 4 decimals
``pred``, ``pred_e4``  the same two without the regrouped bytes, still readable
``rows_of``, ``rows``  rows of another file of the same weights (the test subset within the full test)
``same_as``            the same weights under another name

Bytes are grouped by their position in the number, which compresses better.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

from . import job_folders

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")
PRED = RESULTS / "predictions"
SPLITS = ("val", "val_pool", "test_subset", "test")
N_ANSWERS = 30
MISSING_E4 = -32768
MAX_FILE_BYTES = 20_000_000   # _write refuses more
MANIFEST_COLUMNS = ["file", "job", "stage", "split", "rows", "dtype", "encoding", "sha256", "source", "note"]
WEIGHTS = {"kept": "best_on_val_pool", "last": "last"}   # the two scored sets of weights of a later run
RECORDED = {"val": "val", "val_pool": "valpool", "test_subset": "test", "test": "full_test"}   # <stage>_<this>_rmse in job.json


# reading

def name(job: str, stage: str, split: str) -> str:
    return f"{job}/{stage}.{split}.npz"


def shown(job: str, stage: str, split: str) -> str:
    return f"results/predictions/{name(job, stage, split)}"


def have(job: str, stage: str, split: str) -> bool:
    return (PRED / name(job, stage, split)).exists()


def _text(z, key: str) -> str:
    return str(z[key][()])


_IDS: dict[str, list[str]] = {}


def ids(split: str) -> list[str]:
    if split not in _IDS:
        with np.load(PRED / "ids" / f"{split}.npz") as z:
            _IDS[split] = [b.decode("ascii") for b in z["ids"]]
    return _IDS[split]


def ids_sha(id_list) -> str:
    return hashlib.sha256("\n".join(id_list).encode("ascii")).hexdigest()


def load(job: str, stage: str, split: str) -> np.ndarray:
    """The predictions as the run wrote them, in the order of ``ids(split)``: float32 for a saved array, float64 with
    NaN for text."""
    with np.load(PRED / name(job, stage, split)) as z:
        if _text(z, "split") != split or _text(z, "ids_sha256") != ids_sha(ids(split)):
            raise AssertionError(f"{name(job, stage, split)}: not aligned to results/predictions/ids/{split}.npz")
        if "same_as" in z:
            other_job, rest = _text(z, "same_as").split("/")
            return load(other_job, rest[: -len(f".{split}.npz")], split)
        if "rows_of" in z:
            other_job, rest = _text(z, "rows_of").split("/")
            other_stage, other_split = rest[: -len(".npz")].rsplit(".", 1)
            pred = load(other_job, other_stage, other_split)[z["rows"]]
        elif "pred_e4" in z or "pred_e4_bytes" in z:
            e4 = z["pred_e4"] if "pred_e4" in z else _unshuffle(z["pred_e4_bytes"], "<i2")
            pred = np.where(e4 == MISSING_E4, np.nan, e4.astype(np.float64) / 10000.0)
        else:
            pred = z["pred"] if "pred" in z else _unshuffle(z["pred_bytes"], "<f4")
    if pred.shape != (len(ids(split)), N_ANSWERS):
        raise AssertionError(f"{name(job, stage, split)}: shape {pred.shape}")
    return pred


def source_kind(job: str, stage: str, split: str) -> str:
    """``npy`` for the scored array itself, ``jsonl`` for text rounded to 4 decimals."""
    with np.load(PRED / name(job, stage, split)) as z:
        return _text(z, "source_kind")


def manifest() -> list[dict]:
    path = PRED / "MANIFEST.csv"
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _shuffle(a: np.ndarray) -> np.ndarray:
    """The bytes of a (rows, 30) array grouped by position in the number: uint8, (bytes per number, rows * 30)."""
    little = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    return np.ascontiguousarray(little.view(np.uint8).reshape(-1, a.dtype.itemsize).T)


def _unshuffle(b: np.ndarray, dtype: str) -> np.ndarray:
    a = np.ascontiguousarray(b.T).view(np.dtype(dtype)).reshape(-1, N_ANSWERS)
    return a.astype(a.dtype.newbyteorder("="), copy=False)


def _packed(key: str, a: np.ndarray) -> dict:
    """The byte-shuffled array, checked to read back bit for bit."""
    little = "<f4" if a.dtype == np.float32 else "<i2"
    b = _shuffle(a)
    back = _unshuffle(b, little)
    if back.dtype != a.dtype or back.shape != a.shape or back.tobytes() != a.tobytes():
        raise AssertionError("a byte-shuffled array does not read back bit for bit")
    return {f"{key}_bytes": b}


# writing, the only part that reads runs/

def _npz_bytes(arrays: dict) -> bytes:
    """A compressed .npz with a fixed member date, so the same arrays always give the same bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for key, value in arrays.items():
            member = io.BytesIO()
            np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)
            info = zipfile.ZipInfo(key + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr, info.create_system = zipfile.ZIP_DEFLATED, 0o644 << 16, 3
            z.writestr(info, member.getvalue(), compresslevel=9)
    return buf.getvalue()


def _write(path: Path, data: bytes) -> None:
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"{path.name}: {len(data):,} bytes, more than the {MAX_FILE_BYTES:,} a file under results/predictions/ may have; not written")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def _read_jsonl(path: Path, id_list: list[str]) -> np.ndarray:
    """A predictions.jsonl in the order of ``id_list``. Refuses a file with other galaxies."""
    from vlm.checks import read_predictions

    seen = set()
    with open(path) as fh:
        for line in fh:
            if line.strip():
                seen.add(json.loads(line)["id"])
    if seen != set(id_list):
        raise AssertionError(f"{path}: ids of the file are not the ids of the split ({len(seen)} against {len(id_list)})")
    return read_predictions(str(path), id_list)


def _encode_e4(pred: np.ndarray) -> np.ndarray:
    finite = np.isfinite(pred)
    e4 = np.where(finite, np.rint(np.where(finite, pred, 0.0) * 10000.0), MISSING_E4)
    if e4.min() < MISSING_E4 or e4.max() > 32767 or (e4[finite] == MISSING_E4).any():
        raise AssertionError("a 4-decimal value outside what int16 holds")
    e4 = e4.astype(np.int16)
    back = np.where(e4 == MISSING_E4, np.nan, e4.astype(np.float64) / 10000.0)
    if not np.array_equal(back, pred, equal_nan=True):
        raise AssertionError("the file's values are not 4-decimal numbers: they would not come back bit for bit")
    return e4


def _find(job: str, relative: str) -> Path | None:
    """A file of a job's run folder, or of the copy brought back from the job's VMs."""
    runs = REPO / "runs"
    for p in (runs / job / relative, runs / job / "vm" / job / relative, *sorted((runs / "p3").glob(f"*/vm/runs/{job}/{relative}"))):
        if p.exists():
            return p
    return None


def _stages_from(job: str) -> str | None:
    notes = REPO / "runs" / job / "export_notes.json"
    return json.loads(notes.read_text()).get("stages_from") if notes.exists() else None


def split_ids(split: str, test_ids: list[str]) -> list[str]:
    from vlm import data

    if split == "test":
        return list(test_ids)
    if split == "test_subset":
        return data.read_test_subset_ids()
    pool = data.read_val_ids()
    return pool if split == "val_pool" else pool[:300]


def wanted(job: str, info: dict) -> list[dict]:
    """The arrays of a job that belong here. ``relative`` is the path under ``runs/<job>/``."""
    out = []

    def add(stage, split, relative, **more):
        out.append({"stage": stage, "split": split, "relative": relative,
                    "kind": "npy" if relative.endswith(".npy") else "jsonl", **more})

    kind, numbers = info.get("kind", ""), info.get("numbers") or {}
    if kind == "model job":
        for tag in ("o", "d", "f20", "b", "f"):
            add(tag, "test_subset", f"test_{tag}/predictions.jsonl")
        add("f", "test", "test_f_full/predictions.jsonl")
        for tag in ("o", "d", "b"):   # full-test passes of the prompt stages
            add(tag, "test", f"fulltest_{tag}/predictions.jsonl")
        add("f", "val", "f/final/val_predictions.jsonl")
        for tag, base in (("p", "program_search/scored_"), ("t", "text_search/final/final_")):
            if f"{tag}_val_pool_rmse" in numbers or f"{tag}_test_rmse" in numbers:   # scored on more than the 300
                add(tag, "val_pool", f"{base}val/predictions.jsonl")
                add(tag, "test_subset", f"{base}test_subset/predictions.jsonl")
                add(tag, "test", f"{base}test/predictions.jsonl")
        if "p_superseded_val_pool_rmse" in numbers or "p_superseded_test_rmse" in numbers:   # the winner before a reopened search
            add("p_superseded", "val_pool", "program_search/scored_val_superseded/predictions.jsonl")
            add("p_superseded", "test_subset", "program_search/scored_test_subset_superseded/predictions.jsonl")
        if "f_second_start_full_test_rmse" in numbers:   # has its own folder in the job
            second = f"second_start/vm/runs/{job}"
            add("f_second_start", "test_subset", f"{second}/test_f_second_start/predictions.jsonl")
            add("f_second_start", "test", f"{second}/test_f_full_second_start/predictions.jsonl")
            add("f_second_start", "val", f"{second}/f/final_second_start/val_predictions.jsonl")
    elif kind == "image encoder with a regression head":
        add("linear_probe", "test_subset", "test_linear_probe/predictions.jsonl")
        add("linear_probe", "val", "linear_probe/val_pred.npy")
        add("f20", "test_subset", "test_f20/predictions.jsonl")
        add("f", "test_subset", "test_f/predictions.jsonl")
        add("f", "test", "test_f_full/predictions.jsonl")
        add("f", "val", "f/final/val_pred.npy")
    elif job == "baseline":
        add("as_trained_best", "test", "main/test_best_pred.npy")
        add("as_trained_best", "test_subset", "main/test_subset_best_pred.npy")
        add("as_trained_final", "test_subset", "main/test_subset_last_pred.npy")
        for stage, folder in (("recomputed_bn_best", "rescore_best"), ("recomputed_bn_final", "rescore_last")):
            for split, file in (("test", "test_pred.npy"), ("test_subset", "test_subset_pred.npy"), ("val", "val_pred.npy")):
                add(stage, split, f"{folder}/{file}")
    elif kind and not job.endswith(("-repeat", "-dspy")):   # file searches; -repeat and -dspy have no f
        for split, file in (("test", "test_pred.npy"), ("test_subset", "test_subset_pred.npy"), ("val", "val_pred.npy")):
            add("f", split, f"f/final/{file}")
    for stage, folder in (info.get("later_run_folders") or {}).items():   # folder: runs/<job>/<run>
        run = folder.split("/", 2)[2]
        same = numbers.get(f"{stage}_last_reading") is not None and numbers.get(f"{stage}_last_reading") == numbers.get(f"{stage}_kept_reading")
        for which, prefix in WEIGHTS.items():
            for split in ("val_pool", "test_subset", "test"):
                add(f"{stage}_{which}", split, f"{run}/{prefix}_{split}_pred.npy",
                    same_as=f"{stage}_kept" if which == "last" and same else None)
        for split in ("val_pool", "test_subset", "test"):   # test-time augmentation, if it was run
            relative = f"{run}/{WEIGHTS['kept']}_tta_{split}_pred.npy"
            if _find(job, relative) is not None or have(job, f"{stage}_kept_tta", split):
                add(f"{stage}_kept_tta", split, relative)
    return out


def export(jobs: list[str] | None = None) -> list[dict]:
    """Fill ``results/predictions/`` from runs/, write the manifest and return what was not found. Stored files stay
    when their source is gone. ``jobs`` limits the export and keeps the rows of the other jobs."""
    from vlm import data

    previous = {r["file"]: r for r in manifest()}
    not_kept = PRED / "NOT_KEPT.csv"
    previous_absent = list(csv.DictReader(io.StringIO(not_kept.read_text()))) if not_kept.exists() else []

    def stored(file):   # manifest row of an unchanged file
        row = previous.get(file)
        if row and (PRED / file).exists() and hashlib.sha256((PRED / file).read_bytes()).hexdigest() == row["sha256"]:
            return row
        return None

    test_ids = sorted(data.load_labels("test")["id_str"].tolist())
    all_ids = {split: split_ids(split, test_ids) for split in SPLITS}
    shas = {split: ids_sha(v) for split, v in all_ids.items()}
    for split, v in all_ids.items():
        _write(PRED / "ids" / f"{split}.npz", _npz_bytes({"ids": np.array([s.encode("ascii") for s in v])}))
    _IDS.clear()
    subset_rows = np.array([{g: i for i, g in enumerate(test_ids)}[g] for g in all_ids["test_subset"]], dtype=np.int32)
    rows, absent, kept_files = [], [], {"MANIFEST.csv", "NOT_KEPT.csv", *(f"ids/{s}.npz" for s in SPLITS)}
    for path in job_folders.glob(RESULTS, "*/job.json"):
        job = path.parent.name
        if jobs and job not in jobs:
            for file, row in previous.items():
                if row["job"] == job and stored(file):
                    rows.append(row)
                    kept_files.add(file)
            absent.extend(a for a in previous_absent if a["job"] == job)
            continue
        info = json.loads(path.read_text())
        other = _stages_from(job)
        arrays: dict[tuple, np.ndarray] = {}
        # the full test comes before its subset
        for w in sorted(wanted(job, info), key=lambda w: (w["stage"], SPLITS.index(w["split"]) * -1)):
            stage, split, file = w["stage"], w["split"], name(job, w["stage"], w["split"])
            base = {"split": split, "ids_sha256": shas[split], "source_kind": w["kind"]}
            row = {"file": file, "job": job, "stage": stage, "split": split, "rows": len(all_ids[split]),
                   "dtype": "float32" if w["kind"] == "npy" else "float64"}
            if w.get("same_as"):
                target = name(job, w["same_as"], split)
                if not (PRED / target).exists():
                    absent.append({"job": job, "stage": stage, "split": split, "source": f"runs/{job}/{w['relative']}",
                                   "reason": "the same weights as the kept ones, whose file is not there"})
                    continue
                data_bytes = _npz_bytes(dict(base, same_as=target))
                row.update(encoding=f"same as {target}", source=f"runs/{job}/{w['relative'].replace(WEIGHTS['last'] + '_', WEIGHTS['kept'] + '_', 1)}",
                           note="the last weights are the kept ones: scored once")
            else:
                found, origin = _find(job, w["relative"]), job
                if found is None and other:   # stages that ran as a separate job on a second VM
                    found, origin = _find(other, w["relative"]), other
                if found is None and stored(file):
                    rows.append(stored(file))
                    kept_files.add(file)
                    continue
                if found is None:
                    recorded = (info.get("numbers") or {}).get(f"{stage}_{RECORDED[split]}_rmse")
                    absent.append({"job": job, "stage": stage, "split": split, "source": f"runs/{job}/{w['relative']}",
                                   "reason": "a score is recorded but its prediction file was not kept" if recorded is not None
                                   else "not scored on this split (the records hold no number for it)"})
                    continue
                if w["kind"] == "npy":
                    pred = np.load(found)
                    if pred.dtype != np.float32 or pred.shape != (len(all_ids[split]), N_ANSWERS):
                        raise AssertionError(f"{found}: {pred.dtype} {pred.shape}")
                    full = arrays.get((stage, "test"))
                    if split == "test_subset" and full is not None and np.array_equal(full[subset_rows], pred, equal_nan=True) \
                            and full[subset_rows].tobytes() == pred.tobytes():
                        target = name(job, stage, "test")
                        data_bytes = _npz_bytes(dict(base, rows_of=target, rows=subset_rows))
                        row.update(encoding=f"rows of {target}", note="bit for bit the test-subset rows of the full-test array")
                    else:
                        data_bytes = _npz_bytes(dict(base, **_packed("pred", pred)))
                        row.update(encoding="float32, bytes shuffled")
                    arrays[(stage, split)] = pred
                else:
                    pred = _read_jsonl(found, all_ids[split])
                    data_bytes = _npz_bytes(dict(base, **_packed("pred_e4", _encode_e4(pred))))
                    row.update(encoding="int16 x 1e-4, -32768 = no value, bytes shuffled")
                row["source"] = f"runs/{origin}/{w['relative']}"
            _write(PRED / file, data_bytes)
            if not w.get("same_as"):   # must give back the run's values
                back = load(job, stage, split)
                same = back.dtype == pred.dtype and (back.tobytes() == pred.tobytes() if w["kind"] == "npy"
                                                     else np.array_equal(back, pred, equal_nan=True))
                if not same:
                    raise AssertionError(f"{file}: the stored file does not give back the values of {found}")
            row["sha256"] = hashlib.sha256(data_bytes).hexdigest()
            rows.append(row)
            kept_files.add(file)
    kept_files |= export_candidates(jobs)
    for path in sorted(p for p in PRED.rglob("*") if p.is_file()):   # delete what no job asks for
        if str(path.relative_to(PRED)) not in kept_files:
            path.unlink()
    for split in SPLITS:
        data_bytes = (PRED / "ids" / f"{split}.npz").read_bytes()
        rows.append({"file": f"ids/{split}.npz", "job": "", "stage": "ids", "split": split, "rows": len(all_ids[split]), "dtype": "bytes",
                     "encoding": "ascii ids", "sha256": hashlib.sha256(data_bytes).hexdigest(),
                     "source": {"test": "the official test split, sorted by id", "test_subset": "vlm/splits/test_subset_ids.txt",
                                "val_pool": "vlm/splits/val_ids.txt", "val": "vlm/splits/val_ids.txt, the first 300"}[split]})
    rows.sort(key=lambda r: (r["job"] == "", r["job"], r["stage"], SPLITS.index(r["split"])))
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") or "" for c in MANIFEST_COLUMNS})
    _write(PRED / "MANIFEST.csv", out.getvalue().encode())
    # every file must read back
    for job, stage, split in ((r["job"], r["stage"], r["split"]) for r in rows if r["job"]):
        load(job, stage, split)
    absent.sort(key=lambda a: (a["job"], a["stage"], a["split"]))
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=["job", "stage", "split", "source", "reason"], lineterminator="\n")
    w.writeheader()
    w.writerows(absent)
    _write(PRED / "NOT_KEPT.csv", out.getvalue().encode())
    return absent


CANDIDATES = "search_candidates"
SEARCH_FOLDERS = {"A": "program_search", "B": "text_search"}
CANDIDATE_COLUMNS = ["file", "job", "variant", "round", "candidate", "split", "rows", "dtype", "encoding", "sha256",
                     "source", "note"]
CANDIDATE_NOTE = "the search's own scoring pass of this candidate on the 300"


def candidate_name(job: str, variant: str, round_: int) -> str:
    return f"{CANDIDATES}/{job}/{variant}/round_{int(round_):02d}.val.npz"


def candidates_manifest() -> list[dict]:
    path = PRED / CANDIDATES / "MANIFEST.csv"
    return list(csv.DictReader(io.StringIO(path.read_text()))) if path.exists() else []


def load_candidate(job: str, variant: str, round_: int) -> np.ndarray:
    """A candidate's predictions on the 300, NaN for no number."""
    file = candidate_name(job, variant, round_)
    with np.load(PRED / file) as z:
        if _text(z, "split") != "val" or _text(z, "ids_sha256") != ids_sha(ids("val")):
            raise AssertionError(f"{file}: not aligned to results/predictions/ids/val.npz")
        e4 = _unshuffle(z["pred_e4_bytes"], "<i2")
    pred = np.where(e4 == MISSING_E4, np.nan, e4.astype(np.float64) / 10000.0)
    if pred.shape != (len(ids("val")), N_ANSWERS):
        raise AssertionError(f"{file}: shape {pred.shape}")
    return pred


def scored_candidates(job: str, variant: str) -> list[dict]:
    """The finished candidates of one search in round order."""
    path = RESULTS / "jobs" / job / SEARCH_FOLDERS[variant] / "candidates.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sorted((r for r in rows if r.get("state") == "done" and not r.get("outside_the_search")),
                  key=lambda r: int(r["round"]))


def export_candidates(jobs: list[str] | None = None) -> set[str]:
    """Store the candidates' predictions on the 300 and return the files kept. Stored files stay when their source is
    gone."""
    previous = {r["file"]: r for r in candidates_manifest()}
    val_ids = ids("val")
    sha = ids_sha(val_ids)
    rows = []
    for job_json in job_folders.glob(RESULTS, "*/job.json"):
        job = job_json.parent.name
        for variant, folder in SEARCH_FOLDERS.items():
            for c in scored_candidates(job, variant):
                file = candidate_name(job, variant, c["round"])
                old = previous.get(file)
                kept = old and (PRED / file).exists() and hashlib.sha256((PRED / file).read_bytes()).hexdigest() == old["sha256"]
                relative = f"{folder}/{c['run_folder']}/val_predictions.jsonl"
                found = _find(job, relative) if not jobs or job in jobs else None
                if found is None:
                    if kept:
                        rows.append(old)
                        continue
                    if jobs and job not in jobs:
                        continue
                    print(f"{job} variant {variant} round {c['round']}: no scoring file runs/{job}/{relative}; not kept")
                    continue
                pred = _read_jsonl(found, val_ids)
                data_bytes = _npz_bytes({"split": "val", "ids_sha256": sha, "source_kind": "jsonl",
                                         **_packed("pred_e4", _encode_e4(pred))})
                _write(PRED / file, data_bytes)
                if not np.array_equal(load_candidate(job, variant, c["round"]), pred, equal_nan=True):
                    raise AssertionError(f"{file}: the stored file does not give back the values of {found}")
                rows.append({"file": file, "job": job, "variant": variant, "round": int(c["round"]),
                             "candidate": c["candidate"], "split": "val", "rows": len(val_ids), "dtype": "float64",
                             "encoding": "int16 x 1e-4, -32768 = no value, bytes shuffled",
                             "sha256": hashlib.sha256(data_bytes).hexdigest(), "source": f"runs/{job}/{relative}",
                             "note": CANDIDATE_NOTE})
    rows.sort(key=lambda r: (r["job"], r["variant"], int(r["round"])))
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=CANDIDATE_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in CANDIDATE_COLUMNS})
    _write(PRED / CANDIDATES / "MANIFEST.csv", out.getvalue().encode())
    return {r["file"] for r in rows} | {f"{CANDIDATES}/MANIFEST.csv"}


def main():
    if sys.argv[1:2] == ["list"]:
        for r in manifest():
            print(r["file"], r["rows"], r["dtype"], r["encoding"], sep="\t")
        return 0
    if not (REPO / "runs").exists():
        print("runs/ is not here: results/predictions/ is used as it is")
        return 0
    absent = export(sys.argv[1:] or None)
    files = [p for p in PRED.rglob("*.npz")]
    print(json.dumps({"files": len(files), "bytes": sum(p.stat().st_size for p in files), "not_kept": len(absent)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
