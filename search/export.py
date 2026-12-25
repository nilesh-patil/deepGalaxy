"""Copy what the tables and a rerun need from ``runs/`` into ``results/``.

    python -m search.export                 every job found under runs/
    python -m search.export qwen35-08b      one job
    python -m search.export program-search [job ...]   only the program searches and their table

``results/jobs/<job>/`` gets the numbers, candidates, winner, prompts, seeds and training logs. With ``GZ2_DIR`` set the
predictions go to ``results/predictions/`` as well. The tables are rebuilt at the end, from ``results/`` only.

Home paths, VM names and cloud project names are replaced in the copies. Model weights and adapters are left out.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

from .text_cost import first_generation_cost

from encoders.config import ENCODERS
from vlm import data
from vlm.models import MODELS
from vlm.score import scorer_fingerprint

from search.reflect import GIVEN, LEGACY_SETTING

from . import job_folders

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")   # set it to another folder for a dry run
SKIP = ("smoke", "phase0", "phase1")   # not jobs of the experiment
LADDER = "open model search"
FORMULATION = "formulation search for a plain transformer"   # also one training file per candidate
EARLY = ("scored early by accident: a driver restart ended the search before its last run and the best run so far was "
         "scored on the test subset; not a result of the experiment, never shown to the proposer, used in no decision")
_JOB = ""   # VM names are rewritten relative to this job
# later two-hour runs, their weights copied every 5 minutes and scored on the validation pool after training
LATER_NOTE = "decided after the first finals' test scores were seen; the kept weights are chosen inside the run on validation data only (the pool of 2,000)"
# the same procedure for the repeated file searches, variant C of results/protocol_dspy_autoresearch.md
SEARCH_AGAIN_NOTE = ("the best-validation run of this search's winner, as for the earlier searches (decided after their test scores were "
                     "seen); the kept weights are chosen inside the run on validation data only (the pool of 2,000)")
DSPY_POOL_NOTE = ("; the 1,700 galaxies of the pool outside the first 300 were also the galaxies the metric of the proposer's "
                  "optimisation scored its trial runs on, so this run's pool numbers are not untouched by the search")
CHECKPOINTS = {"best_on_val_pool": "kept", "last": "last"}   # kept = lowest RMSE on the pool of 2,000
GZ2_TRAIN = "Galaxy Zoo 2 training split (170,377 images)"
GZ2_TRAIN_ROWS = 170377
OWN_INPUT = "the winning file's own input code"
SHARED_INPUT = "the shared loader (extra/loader.py): the winning file as adapted to it, images from a uint8 cache of the file's own view"
MORE_DATA = {"desi": GZ2_TRAIN + " and the training rows of Galaxy Zoo DESI (extra/splits), half of every batch each",
             "all": GZ2_TRAIN + " and the training rows of Galaxy Zoo DESI, Hubble and CANDELS (extra/splits), half of every batch each"}
# stage: (folder under results/jobs/<job>, run folder under runs/<job>, seed, training data, input code)
LATER_STAGES = {
    "f_bestval": ("bestval", "f_bestval", 0, GZ2_TRAIN, OWN_INPUT),
    "shared_f_bestval": ("shared_loader/bestval", "sl_f_bestval", 0, GZ2_TRAIN, SHARED_INPUT),
    "shared_f_bestval_seed1": ("shared_loader/bestval_seed1", "sl_f_bestval_s1", 1, GZ2_TRAIN, SHARED_INPUT),
    "shared_f_moredata_desi": ("shared_loader/moredata_desi", "sl_f_moredata_desi", 0, MORE_DATA["desi"], SHARED_INPUT),
    "shared_f_moredata_all": ("shared_loader/moredata_all", "sl_f_moredata_all", 0, MORE_DATA["all"], SHARED_INPUT),
    "shared_f_moredata_all_seed1": ("shared_loader/moredata_all_seed1", "sl_f_moredata_all_s1", 1, MORE_DATA["all"], SHARED_INPUT),
}
SHARED_NOTE = {
    "cnn-search": "on the shared loader the augmentation is one of the 8 symmetries of the square per image; the random scale, shift and free "
                  "rotation that this file's search selected do not happen there",
    "tf-search": "on the shared loader the augmentation is the file's own (a turn and a mirror of the log-polar view); its view is computed "
                 "without the library call of the winning file and differs from it by at most one grey level in a few cells per image; "
                 "rows come in permutation passes from the host instead of being drawn with replacement on the GPU",
}
# where a winning file holds the weights it would be scored with during training (cnn/readings.py)
READINGS = {
    "cnn-search": {"every_seconds": 300, "weights_in": "ema", "state_in": None,
                   "why": "the file trains with train_on_batch, so the model's variables are the weights at every step; from half "
                          "of the budget on it keeps an average of the weights in the local list `ema` and puts it into the model "
                          "when training ends. A reading takes the average once it exists, the model's variables before."},
    "tf-search": {"every_seconds": 300, "weights_in": "state.tv", "state_in": "state.ntv",
                  "why": "the file trains with its own jitted step on the lists state['tv'] / state['ntv'] and writes them into the "
                         "model only when training ends; a reading takes them from there."},
}


SHARED_SEEDS = {"first_seed": 0, "literals": [{"text": "\nSEED = 0\n", "count": 1, "becomes": "\nSEED = {seed}\n"}],
                "governs": "the one seed of the file: initial weights and dropout (keras.utils.set_random_seed) and, through the shared "
                           "loader, which rows every step holds and how each image is augmented",
                "not_seeded": "nothing in the input; the arithmetic on the GPU is not bit-reproducible from run to run"}

# seed literals of each winning file, replaced by search/rerun.py --seed
SEEDS = {
    "cnn-search": {"first_seed": 0, "literals": [
        {"text": "keras.utils.set_random_seed(0)", "count": 1, "becomes": "keras.utils.set_random_seed({seed})"},
        {"text": "np.random.default_rng(0)", "count": 1, "becomes": "np.random.default_rng({seed})"}],
        "governs": "initial weights of the new head and dropout (set_random_seed); the order of the training images (default_rng)",
        "not_seeded": "augmentation draws: each loader process seeds its generator from the operating system for every batch"},
    "tf-search": {"first_seed": 0, "literals": [
        {"text": "keras.utils.set_random_seed(0)", "count": 1, "becomes": "keras.utils.set_random_seed({seed})"},
        {"text": "np.random.default_rng(0)", "count": 1, "becomes": "np.random.default_rng({seed})"},
        {"text": "jax.random.PRNGKey(1)", "count": 1, "becomes": "jax.random.PRNGKey({seed_plus_1})"}],
        "governs": "initial weights (set_random_seed); the order of the first pass over the images (default_rng); which images "
                   "and which rotations and mirrors every later batch draws on the GPU (PRNGKey)",
        "not_seeded": "the order in which the threads of the first pass deliver their batches"},
}


FAILED_RUN = "_failed_flat"   # folder suffix of a later run that failed and was run again


def failed_later_run(job: str, stage: str, out: Path) -> dict | None:
    """Copies the records of a failed and repeated later run, without its test numbers."""
    folder, run = LATER_STAGES[stage][:2]
    found = find(job, f"{run}{FAILED_RUN}/record.json")
    if not found:
        return None
    dest = out / f"{folder}{FAILED_RUN}"
    for name, src in (("record.json", found), ("stored_record.json", found.parent.parent / f"{run}{FAILED_RUN}_stored" / "record.json")):
        if src.exists():
            rec = json.loads(src.read_text())
            for key in ("test", "test_subset", "test_checks", "test_subset_checks"):
                rec.pop(key, None)
            for mark in (rec.get("checkpoints") or {}).values():
                for key in ("test", "test_subset", "test_checks", "test_subset_checks"):
                    mark.pop(key, None)
            write_json(dest / name, rec)
    rec = json.loads(found.read_text())
    return {"folder": f"{folder}{FAILED_RUN}", "state": rec.get("state"), "why": rec.get("failed")}


def later_stage(job: str, stage: str, out: Path, numbers: dict) -> dict | None:
    """Copies the record of a later run and adds its numbers as ``<stage>_kept`` and ``<stage>_last``."""
    folder, run, seed, data_seen, input_code = LATER_STAGES[stage]
    found = find(job, f"{run}/record.json")
    if not found:
        return None
    rec = json.loads(found.read_text())
    if rec.get("state") != "done":
        return None
    write_json(out / folder / "record.json", rec)
    log = found.parent / "train_log.jsonl"
    if log.exists():
        shutil.copy(log, out / folder / "train_log.jsonl")
    marks = rec.get("checkpoints") or {}
    later = found.parent / "stored_scores.json"   # test scores computed after the run
    stored = json.loads(later.read_text()) if later.exists() else None
    if stored:
        write_json(out / folder / "stored_scores.json", stored)
    tta = found.parent / "tta_scores.json"   # test-time augmentation over the 8 symmetries
    if tta.exists():
        scores = json.loads(tta.read_text())
        write_json(out / folder / "tta_scores.json", scores)
        over = ((scores.get("checkpoints") or {}).get("best_on_val_pool") or {}).get("over_symmetries") or {}
        write_json(out / "tta" / f"{stage}_kept_tta.json", {
            "what": "the augmented predictions of the kept weights on the validation pool, the test subset and the test split: "
                    "seconds from the first to the last of them on the run's GPU; rebuilding the model and checking that the "
                    "stored weights reproduce the earlier validation predictions came before and is not included",
            "elapsed_seconds": over.get("elapsed_seconds"), "source": f"{folder}/tta_scores.json"})
    for name, short in CHECKPOINTS.items():
        mark, scored = marks.get(name) or {}, (stored or {}).get("checkpoints") or {}
        same = mark.get("same_weights_as")   # identical weights are scored once, under the other name
        mark = dict(marks[same] if same else mark)
        extra = scored.get(name) or scored.get(same) or {}
        extra = scored[extra["same_weights_as"]] if "same_weights_as" in extra else extra
        mark.update({k: v for k, v in extra.items() if k.startswith("test")})
        for key, split in (("val", "val"), ("valpool", "val_pool"), ("test", "test_subset"), ("full_test", "test")):
            if mark.get(split):
                numbers[f"{stage}_{short}_{key}_rmse"] = mark[split]["rmse"]
                numbers[f"{stage}_{short}_{key}_checks"] = mark.get(f"{split}_checks")
        numbers[f"{stage}_{short}_reading"], numbers[f"{stage}_{short}_minute"] = mark.get("reading"), mark.get("minute")
        numbers[f"{stage}_{short}_images_seen"] = mark.get("images_seen")
    readings = rec.get("readings") or {}
    data = rec.get("train_data") if isinstance(rec.get("train_data"), dict) else {}
    seen, seconds = rec.get("images_seen"), rec.get("train_seconds")
    per_set = data.get("images_per_set") or {"gz2": seen}
    numbers.update({f"{stage}_images_seen": seen, f"{stage}_train_seconds": seconds, f"{stage}_steps": rec.get("steps"),
                    f"{stage}_params": rec.get("params"), f"{stage}_readings": readings.get("n_readings"),
                    f"{stage}_seconds_copying_inside_clock": readings.get("seconds_inside_clock"),
                    f"{stage}_seconds_scoring_val_subset_after_clock": readings.get("seconds_scoring_val_subset_after_clock"),
                    f"{stage}_seconds_scoring_rest_of_pool_after_clock": readings.get("seconds_scoring_rest_of_pool_after_clock"),
                    f"{stage}_images_per_second": rec.get("images_per_second") or (round(seen / seconds, 1) if seen and seconds else None),
                    f"{stage}_images_per_second_after_first_step": rec.get("images_per_second_after_first_step"),
                    f"{stage}_images_seen_per_set": per_set,
                    f"{stage}_passes_over_gz2_train": data.get("passes_over_gz2_train")
                    or (round(per_set["gz2"] / GZ2_TRAIN_ROWS, 4) if per_set.get("gz2") else None),
                    f"{stage}_seed": seed, f"{stage}_input_code": input_code,
                    f"{stage}_training_data": data_seen,
                    f"{stage}_note": (SEARCH_AGAIN_NOTE + (DSPY_POOL_NOTE if job.endswith("-dspy") else "")
                                           if job.endswith(("-repeat", "-dspy")) else LATER_NOTE) + ("; " + SHARED_NOTE[job] if input_code == SHARED_INPUT and job in SHARED_NOTE else "")})
    return rec


def shared_loader_files(job: str, out: Path) -> None:
    """Copies the winning file as adapted to the shared loader, with its seeds and readings."""
    kept = sorted((RUNS / job / "shared_loader").glob("candidate_v*_*.py"), key=lambda p: int(p.name.split("_")[1][1:]))
    if not kept:
        return
    (out / "shared_loader").mkdir(parents=True, exist_ok=True)
    shutil.copy(kept[-1], out / "shared_loader" / "candidate.py")
    write_json(out / "shared_loader" / "readings.json", READINGS[job])
    write_json(out / "shared_loader" / "seeds.json", SHARED_SEEDS)
    write_json(out / "shared_loader" / "adaptation.json", {
        "what": "the winning file of the search rewritten once, by the proposer without tools, to take its batches from the shared loader; "
                "no run of it was scored before it was fixed",
        "versions": len(kept), "repairs": len(kept) - 1, "request": "search/adapt.py",
        "sha256_of_file": hashlib.sha256(kept[-1].read_bytes()).hexdigest(), "lines": len(kept[-1].read_text().splitlines())})


def slot(name: str, job: str) -> str:
    """A VM name as its place in the job: ``first``, ``w2`` and so on, or ``reused-from-<job>``."""
    m = re.fullmatch(r"galaxy-(.+?)(?:-w(\d+))?", name)
    if not m:
        return name
    if name == f"galaxy-{job}":
        return "first"
    base, n = m.groups()
    return f"w{n}" if base == job and n else f"reused-from-{base}"


def scrub(text: str) -> str:
    # quoted VM names
    text = re.sub(r'"(galaxy-[a-z0-9.]+(?:-[a-z0-9.]+)*)((?: \(old rules\))?)"',
                  lambda m: f'"{slot(m.group(1), _JOB)}{m.group(2)}"', text)
    jobs = sorted((p.parent.name for p in RUNS.glob("*/state.json")), key=len, reverse=True)   # and in sentences
    if jobs:
        text = re.sub(r"\bgalaxy-(?:" + "|".join(map(re.escape, jobs)) + r")(?:-w\d+)?(?![-\w])", lambda m: slot(m.group(0), _JOB), text)
    text = text.replace(str(Path.home()), "~")
    text = re.sub(r"/home/[^/\s\"'\\]+", "~", text)
    text = text.replace(Path.home().name, "user")   # the end of a path that was cut off
    return re.sub(r"projects/[a-z][-a-z0-9]+/", "projects/<project>/", text)


def scrub_proposer(text: str) -> str:
    """``scrub`` plus the names in ``search/scrub_names.py``."""
    from .scrub_names import names_out

    return names_out(scrub(text))


def copy_proposer(source: Path, target: Path) -> None:
    shutil.rmtree(target, ignore_errors=True)
    for f in sorted(source.rglob("*")):
        if f.is_dir() or f.suffix == ".npy":
            continue
        dest = target / f.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(scrub_proposer(f.read_text(errors="replace")))


def copy_log(source: Path, target: Path) -> None:
    if source.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(scrub(json.dumps(obj, indent=1)) + "\n")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


_ALSO: dict[str, str] = {}


def hand_notes(job: str) -> dict:
    """Hand-written notes of a job (``export_notes.json``) on its state, on single runs and on related jobs."""
    path = RUNS / job / "export_notes.json"
    return json.loads(path.read_text()) if path.exists() else {}


def find(job: str, relative: str) -> Path | None:
    """A file of the job, from the driver's folder or the copies brought back from the VMs."""
    for p in (RUNS / job / relative, RUNS / job / "vm" / job / relative, *sorted((RUNS / "p3").glob(f"*/vm/runs/{job}/{relative}"))):
        if p.exists():
            return p
    other = _ALSO.get(job)   # some stages ran as a separate job
    return find(other, relative) if other else None


PROMPT_STAGES = ("o", "d", "b")
_TEST_LABELS: list = []


def prompt_full_test(job: str, out: Path, numbers: dict) -> None:
    """Adds the full-test numbers of the prompt stages and copies their records.

    The constant-answer checks are recomputed from the saved predictions.
    """
    from vlm.checks import constant_checks, read_predictions

    for tag in PROMPT_STAGES:
        rec, pred = find(job, f"fulltest_{tag}/record.json"), find(job, f"fulltest_{tag}/predictions.jsonl")
        if not (rec and pred):
            continue
        record = json.loads(rec.read_text())
        if not _TEST_LABELS:
            df = data.load_labels("test")
            _TEST_LABELS.append((df["id_str"].tolist(), df[data.FRACTION_COLUMNS].to_numpy(), df[data.VOTES_COLUMNS].to_numpy()))
        ids, targets, votes = _TEST_LABELS[0]
        if record.get("split") != "test" or record.get("n") != len(ids):
            raise AssertionError(f"{rec}: not a pass over the whole test split")
        checks = constant_checks(read_predictions(str(pred), ids), targets, votes)
        if abs(checks["rmse"] - record["result"]["rmse"]) > 1e-4:   # predictions are saved with four decimals
            raise AssertionError(f"{pred}: scores {checks['rmse']}, its record says {record['result']['rmse']}")
        numbers[f"{tag}_full_test_rmse"] = record["result"]["rmse"]
        numbers[f"{tag}_full_test_n"] = record["n"]
        numbers[f"{tag}_full_test_unparsed"] = record["result"]["n_missing"]
        numbers[f"{tag}_full_test_checks"] = {k: round(v, 4) for k, v in checks.items()}
        numbers[f"{tag}_full_test_seconds_per_image"] = round(record["predict"]["seconds"] / record["n"], 4)
        write_json(out / "records" / f"test_{tag}_full.json", record)
        write_json(out / "records" / f"test_{tag}_full_checks.json", checks)


# folders of the scoring passes under runs/<job>/, for stage p (variant A) and stage t (variant B)
PROGRAM_STAGES = {"p": {"val": "program_search/scored_val", "test_subset": "program_search/scored_test_subset",
                        "test": "program_search/scored_test"},
                  "t": {"val": "text_search/final/final_val", "test_subset": "text_search/final/final_test_subset",
                        "test": "text_search/final/final_test"},
                  # the winner before a search was reopened (protocol, Revision 4) has no complete full-test pass
                  "p_superseded": {"val": "program_search/scored_val_superseded",
                                   "test_subset": "program_search/scored_test_subset_superseded"}}
SUPERSEDED = "superseded by the reopened search"
PROGRAM_NUMBER = {"val": "val_pool", "test_subset": "test", "test": "full_test"}


def program_stage_numbers(job: str, out: Path, numbers: dict) -> None:
    """Adds the numbers of stages p and t on all three splits and copies their records."""
    from vlm.checks import constant_checks, read_predictions

    for tag, folders in PROGRAM_STAGES.items():
        for split, folder in folders.items():
            rec, pred = find(job, f"{folder}/record.json"), find(job, f"{folder}/predictions.jsonl")
            if not (rec and pred):
                continue
            record = json.loads(rec.read_text())
            if record.get("state") != "done":
                continue
            res = record["result"]
            want = {"val": len(data.read_val_ids()), "test_subset": len(data.read_test_subset_ids())}.get(split)
            # passes joined from id ranges name the split in split_parts
            named = record.get("split") or (record.get("split_parts") or {}).get("split")
            if named != split or (want is not None and res["n_galaxies"] != want) \
                    or (split == "test" and record.get("split_parts") and not record.get("ids_exactly_once")):
                raise AssertionError(f"{rec}: not a pass over the whole {split} split")
            key = f"{tag}_{PROGRAM_NUMBER[split]}"
            numbers[f"{key}_rmse"] = res["rmse"]
            if tag.endswith("_superseded"):
                numbers[f"{tag}_note"] = SUPERSEDED
            if split == "test_subset":
                write_json(out / "records" / f"test_{tag}.json", record)
            if split != "test":
                continue
            if not _TEST_LABELS:
                df = data.load_labels("test")
                _TEST_LABELS.append((df["id_str"].tolist(), df[data.FRACTION_COLUMNS].to_numpy(), df[data.VOTES_COLUMNS].to_numpy()))
            ids, targets, votes = _TEST_LABELS[0]
            if res["n_galaxies"] != len(ids):
                raise AssertionError(f"{rec}: not a pass over the whole test split")
            checks = constant_checks(read_predictions(str(pred), ids), targets, votes)
            if abs(checks["rmse"] - res["rmse"]) > 1e-4:
                raise AssertionError(f"{pred}: scores {checks['rmse']}, its record says {res['rmse']}")
            numbers[f"{key}_n"] = res["n_galaxies"]
            numbers[f"{key}_unparsed"] = res["n_missing"]
            numbers[f"{key}_checks"] = {k: round(v, 4) for k, v in checks.items()}
            numbers[f"{key}_seconds_per_image"] = round(record["seconds"]["score"] / res["n_galaxies"], 4)
            write_json(out / "records" / f"test_{tag}_full.json", record)
            write_json(out / "records" / f"test_{tag}_full_checks.json", checks)


def ids_read_of(job: str, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ids = r.get("ids_read")
        if ids is None:
            rec = find(job, f"f/round_{r.get('round', 0):02d}/record.json")
            ids = json.loads(rec.read_text()).get("ids_read") if rec else None
        if ids:
            out.append({"run": f"search run {r.get('round')}", "ids_read": ids})
    for name in ("f/final", "test_o", "test_d", "test_f20", "test_f", "test_f_full", "test_b", "as_written", "f_bestval", "f_moredata"):
        rec = find(job, f"{name}/record.json")
        ids = json.loads(rec.read_text()).get("ids_read") if rec else None
        if ids:
            out.append({"run": name, "ids_read": ids})
    return out


PROGRAM_SEARCH_FILES = ("candidates.jsonl", "summary.json", "generations.jsonl", "machines.jsonl", "restarts.jsonl",
                        "scored_expected_full_test.json",
                        # rows and generations of a reopened search as first logged (protocol, Revision 4)
                        "rounds_lost_to_reader.jsonl", "generations_lost_to_reader.jsonl", "reopened.json",
                        # scoring of the winner before the reopening
                        "scored_expected_full_test_superseded.json", "scored_full_test_placement_superseded.json",
                        "scored_test_superseded/stopped.json",
                        # VM time of a full test that needed two starts
                        "scored_test/full_test_cost.json")
PROGRAM_WINNER_FILES = ("candidate.py", "program.json", "record.json", "stored_prompt.txt", "val_predictions.jsonl")
PROGRAM_RUN_FILES = ("record.json", "program.json")


# variant B: what comes after the search
TEXT_SEARCH_FILES = ("given.json", "two_hour/plan.json", "two_hour/result.json", "two_hour/kept/adapter_sha256.json",
                     "two_hour/train/record.json", "gepa/result.json", "gepa/record.json", "gepa/program.json",
                     "gepa/candidate.py", "gepa/gate/calls.jsonl", "gepa/before_same_galaxies/record.json",
                     "final/expected_gpu_hours.json", "final/expected_full_test_measured.json", "final/result.json", "final/final_test/split_parts.json",
                     # a full test that needed two starts
                     "final/final_test_starts.json",
                     "final_cost.json",
                     # the given candidate scored once more, for information
                     "given_again/result.json", "given_again/trial/record.json", "given_again/run/record.json",
                     "given_again/run/record/record.json", "given_again/run/train/record.json",
                     # a 2-hour run stopped because the search was reopened
                     "two_hour_stopped_search_reopened/plan.json", "two_hour_stopped_search_reopened/started.json")
TEXT_SEARCH_TEXT = ("given.py", "winner/config.yaml", "winner_superseded/config.yaml",
                    "two_hour_stopped_search_reopened/note.txt")


def program_worker(name, job: str):
    if not isinstance(name, str):
        return name
    m = re.fullmatch(r"(?:galaxy-)?(?:ps\d?|tb)-" + re.escape(job) + r"(?:-w(\d+))?", name)   # ps2-: after a reopening
    return name if not m else (f"w{m.group(1)}" if m.group(1) else "first")


CHECK_FILES = ("program_search/winner_check.json", "text_search/final_check.json")   # hand-written, kept by an export


def kept_checks(job_out: Path) -> dict:
    return {name: (job_out / name).read_bytes() for name in CHECK_FILES if (job_out / name).is_file()}


def restore_checks(job_out: Path, kept: dict) -> None:
    for name, raw in kept.items():
        (job_out / name).parent.mkdir(parents=True, exist_ok=True)
        (job_out / name).write_bytes(raw)


def scrub_program(text: str) -> str:
    """``scrub`` that also replaces the cloud project id."""
    from .scrub_names import project_id
    text = scrub(text)
    pid = project_id()
    return text.replace(pid, "<project>") if pid else text


def export_program_search(job: str, runs: Path | None = None, results: Path | None = None, variant: str = "A") -> bool:
    """Copies a program search (variant A) or a config-and-program search (variant B, ``text_search``).

    Every version of every candidate is kept, with the proposer's requests and replies and the run records. VM logs are
    left out.
    """
    folder = "program_search" if variant == "A" else "text_search"
    src = (runs or RUNS) / job / folder
    if not (src / "candidates.jsonl").exists():
        return False
    out = (results or RESULTS) / "jobs" / job / folder
    checks = kept_checks(out.parent)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    def clean(obj):
        if isinstance(obj, dict):
            return {k: (program_worker(v, job) if k == "worker" else clean(v)) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, str):
            return re.sub(r"\b(?:galaxy-)?(?:ps\d?|tb)-" + re.escape(job) + r"(?:-w\d+)?\b", lambda m: program_worker(m.group(0), job), obj)
        return obj

    def text(path: Path) -> str:
        return scrub_program(clean(path.read_text(errors="replace")))

    scrubbed: dict[int, list[str]] = {}   # round -> files changed by the scrubbing
    for f in sorted((src / "candidates").glob("*.py")):
        (out / "candidates").mkdir(exist_ok=True)
        raw = f.read_text(errors="replace")
        kept = text(f)
        (out / "candidates" / f.name).write_text(kept)
        if kept != raw:
            scrubbed.setdefault(int(f.name.split("_")[0]), []).append(f.name)

    notes = json.loads((src / "notes_on_rounds.json").read_text()) if (src / "notes_on_rounds.json").exists() else {}
    lost_notes = json.loads((src / "notes_on_rounds_lost_to_reader.json").read_text()) \
        if (src / "notes_on_rounds_lost_to_reader.json").exists() else {}   # notes on the rows as first logged

    def mark(r: dict) -> dict:
        if isinstance(r, dict) and str(r.get("round")) in notes:   # hand-written, from notes_on_rounds.json
            r = dict(r, failure_note=notes[str(r["round"])])
        if isinstance(r, dict) and r.get("round") in scrubbed:
            r = dict(r, exported_file_scrubbed=(
                "the exported copy of " + ", ".join(scrubbed[r["round"]]) + " differs from the file as run (whose hash "
                "is the candidate id) only where a home path, username, VM name or project id was replaced"))
        return r

    for name in PROGRAM_SEARCH_FILES:
        if not (src / name).exists():
            continue
        if name.endswith(".jsonl"):
            rows = read_rows(src / name)
            if name == "candidates.jsonl":
                rows = [mark(r) for r in rows]
            elif name == "rounds_lost_to_reader.jsonl":
                rows = [dict(r, failure_note=lost_notes[str(r["round"])]) if str(r.get("round")) in lost_notes else r
                        for r in rows]
            (out / name).write_text("".join(scrub_program(json.dumps(clean(r))) + "\n" for r in rows))
        else:
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            (out / name).write_text(scrub_program(json.dumps(clean(json.loads((src / name).read_text())), indent=1)) + "\n")
    for gen in sorted(src.glob("generation_*")):
        for f in sorted(gen.glob("*")):
            if f.name.endswith((".txt", ".json")) and not f.name.startswith("slot_"):
                (out / gen.name).mkdir(exist_ok=True)
                (out / gen.name / f.name).write_text(text(f))
    for rnd in sorted(src.glob("round_*")):
        for run in sorted(p for p in rnd.iterdir() if p.is_dir() and p.name != "gate"):
            for name in PROGRAM_RUN_FILES + (("train/record.json", "record/record.json") if variant == "B" else ()):
                if (run / name).exists():
                    (out / rnd.name / run.name / name).parent.mkdir(parents=True, exist_ok=True)
                    (out / rnd.name / run.name / name).write_text(text(run / name))
        if (rnd / "gate" / "calls.jsonl").exists():
            (out / rnd.name / "gate").mkdir(parents=True, exist_ok=True)
            (out / rnd.name / "gate" / "calls.jsonl").write_text(text(rnd / "gate" / "calls.jsonl"))
    for folder_name in ("winner", "winner_superseded"):   # winner_superseded: from before a reopening
        if (src / folder_name).exists():
            (out / folder_name).mkdir()
            for name in PROGRAM_WINNER_FILES:
                if (src / folder_name / name).exists():
                    (out / folder_name / name).write_text(text(src / folder_name / name))
    if variant == "B" and (src / "first_generation_cost.json").exists():
        (out / "first_generation_cost.json").write_text(
            json.dumps(first_generation_cost(json.loads((src / "first_generation_cost.json").read_text()),
                                             read_rows(src / "candidates.jsonl")), indent=1) + "\n")
    if variant == "B":
        for name in TEXT_SEARCH_FILES + TEXT_SEARCH_TEXT:
            if (src / name).exists():
                (out / name).parent.mkdir(parents=True, exist_ok=True)
                (out / name).write_text(text(src / name))
    restore_checks(out.parent, checks)
    return True


def export_job(job: str) -> bool:
    """Writes ``results/jobs/<job>`` again, keeping the hand-written check files."""
    hand_checks = kept_checks(RESULTS / "jobs" / job)
    try:
        return _export_job(job)
    finally:
        restore_checks(RESULTS / "jobs" / job, hand_checks)


def _export_job(job: str) -> bool:
    state_file = RUNS / job / "state.json"
    if not state_file.exists():
        return False
    global _JOB
    _JOB = job
    state = json.loads(state_file.read_text())
    model, numbers = state.get("model", ""), state.get("numbers") or {}
    out = RESULTS / "jobs" / job
    if out.exists():
        shutil.rmtree(out)
    checks_file = RUNS / job / "checks.json"
    checks = json.loads(checks_file.read_text()) if checks_file.exists() else {}
    other = hand_notes(job).get("stages_from")
    if other:   # e.g. o and d scored on a second VM during the search
        _ALSO[job] = other
        theirs = json.loads((RUNS / other / "state.json").read_text()).get("numbers") or {}
        numbers = {**{k: v for k, v in theirs.items() if k.split("_")[0] in ("o", "d")}, **numbers}
        their_checks = RUNS / other / "checks.json"
        if their_checks.exists():
            checks = {**json.loads(their_checks.read_text()), **checks}
    second = RUNS / job / "second_start"   # a second two-hour final with the same config and seed
    second_records = {}
    if (second / "collected").exists():
        there = second / "vm" / "runs" / job
        rec = json.loads((there / "f" / "final_second_start" / "record.json").read_text())
        sub = json.loads((there / "test_f_second_start" / "record.json").read_text())
        full = json.loads((there / "test_f_full_second_start" / "record.json").read_text())
        chk = json.loads((second / "checks_computed_from_saved_predictions.json").read_text())
        keep = ("rmse", "rmse_constant", "mean_answer_correlation", "answers_never_changing", "share_identical", "n")
        numbers = dict(numbers, **{
            "f_second_start_note": "second start of the two-hour final: same config, same seed; stage f is the first start; "
                                   "both are reported, neither replaces the other",
            "f_second_start_val_rmse": rec["val"]["rmse"], "f_second_start_val_checks": rec.get("val_checks"),
            "f_second_start_train_seconds": rec.get("train_seconds"), "f_second_start_images_seen": rec.get("images_seen"),
            "f_second_start_ids_read": rec.get("ids_read"),
            "f_second_start_test_rmse": sub["result"]["rmse"], "f_second_start_test_n": sub["result"].get("n_galaxies"),
            "f_second_start_test_unparsed": sub["result"].get("n_missing"), "f_second_start_full_test_unparsed": full["result"].get("n_missing"),
            "f_second_start_test_checks": {k: chk["test_subset"][k] for k in keep},
            "f_second_start_full_test_rmse": full["result"]["rmse"], "f_second_start_full_test_n": full["result"].get("n_galaxies"),
            "f_second_start_full_test_checks": {k: chk["test"][k] for k in keep}})
        second_records = {"final_second_start/record.json": rec, "records/test_f_second_start.json": sub,
                          "records/test_f_second_start_full.json": full,
                          "records/second_start_checks_computed_from_saved_predictions.json": chk}
        second_log = there / "f" / "final_second_start" / "train_log.jsonl"
    rows = read_rows(RUNS / job / "f" / "candidates.jsonl")
    for r in rows:   # before the setting was recorded
        r.setdefault("proposer_setting", GIVEN if r.get("reason") == "the starting config" or str(r.get("based_on", "")).startswith("given:")
                     else LEGACY_SETTING)
    given = RUNS / job / "first_vm_handed_over.json"   # the job began on a VM of another job
    if given.exists():
        first = json.loads(given.read_text())
        label = f"first (reused-from-{first['from_job']})"
        for r in rows:
            if r.get("worker") == f"galaxy-{job}" and r.get("round", 0) >= first.get("from_round", 1):
                r["worker"], r["worker_reused_from"] = label, first["from_job"]
        numbers = {k: (label if v == f"galaxy-{job}" and k in ("f_final_vm", "b_beside") else v) for k, v in numbers.items()}
        numbers["first_vm"] = f"reused-from-{first['from_job']} from search run {first.get('from_round', 1)} on: no zone had a GPU for a new VM"
    for r in rows:   # drop clock times and VM names
        if r.get("infrastructure_note"):
            r["infrastructure_note"] = re.sub(r" on galaxy-[a-z0-9-]+,", " on", re.sub(r" at \d\d:\d\d UTC", "", r["infrastructure_note"]))
    by_hand = hand_notes(job)
    for r in rows:
        extra = by_hand.get("rows", {}).get(str(r.get("round")))
        if extra:
            r["infrastructure_note"] = "; ".join(x for x in (r.get("infrastructure_note"), extra) if x)
    done = [r for r in rows if r.get("state") == "done" and r.get("val_rmse") is not None]
    best = min(done, key=lambda r: r["val_rmse"]) if done else None
    numbers = dict(numbers)
    prompt_full_test(job, out, numbers)
    program_stage_numbers(job, out, numbers)
    info = {"job": job, "model": model, "state": state.get("state"), "failed_stages": state.get("failed_stages") or {},
            "state_note": by_hand.get("state_note"), "numbers": numbers, "checks": checks,
            "data": {"dataset": data.REPO_ID, "revision": data.REVISION},
            "seeds": {"validation_pool": data.VAL_SEED, "test_subset": data.TEST_SUBSET_SEED},
            "scorer": scorer_fingerprint(), "splits": data.splits_fingerprint(),
            "search_runs": len(rows), "best_round": best["round"] if best else None}
    if model in MODELS:
        spec = MODELS[model]
        info.update(kind="model job", framework="PyTorch (transformers, PEFT)", model_repo=spec.repo,
                    model_revision=spec.revision, four_bit=spec.four_bit)
        info.update(model_params=round(spec.params_b * 1e9), model_params_source="safetensors metadata of the model repository, to the nearest million")
        info["seeds"]["prompt_examples"] = 7
        for r in rows:
            if isinstance(r.get("config"), dict):
                (out / "configs").mkdir(parents=True, exist_ok=True)
                (out / "configs" / f"round_{r['round']:02d}.yaml").write_text(yaml.safe_dump(r["config"], sort_keys=False))
        if best:
            (out / "final").mkdir(parents=True, exist_ok=True)
            (out / "final" / "config.yaml").write_text(yaml.safe_dump(best["config"], sort_keys=False))
        for tag in ("d", "b"):
            for name, target in (("prompt_seed.txt", f"{tag}_seed.txt"), ("prompt_optimised.txt", f"{tag}.txt")):
                src = find(job, f"{tag}/{name}")
                if src:
                    (out / "prompts").mkdir(parents=True, exist_ok=True)
                    (out / "prompts" / target).write_text(src.read_text())
            rec = find(job, f"{tag}/record.json")
            if rec:
                write_json(out / f"prompt_search_{tag}.json", json.loads(rec.read_text()))
    elif model in (LADDER, FORMULATION):
        info.update(kind=model, framework="Keras 3 on JAX")
        for sub in ("f", "f_old_rules"):
            folder = RUNS / job / sub / "candidates"
            if folder.exists():
                target = out / ("files" if sub == "f" else "old_rules/files")
                target.mkdir(parents=True, exist_ok=True)
                for f in sorted(folder.glob("*.py")):
                    shutil.copy(f, target / f.name)
        old = read_rows(RUNS / job / "f_old_rules" / "candidates.jsonl")
        if old:
            (out / "old_rules").mkdir(parents=True, exist_ok=True)
            (out / "old_rules" / "candidates.jsonl").write_text("".join(scrub(json.dumps(r)) + "\n" for r in old))
        extra = RUNS / job / "as_written" / "record.json"
        if extra.exists():
            write_json(out / "as_written" / "record.json", json.loads(extra.read_text()))
        if best and best.get("source_file"):
            (out / "final").mkdir(parents=True, exist_ok=True)
            shutil.copy(RUNS / job / "f" / best["source_file"], out / "final" / "candidate.py")
    elif model in ENCODERS:
        info.update(kind="image encoder with a regression head", framework="Keras 3 on JAX (KerasHub weights)")
    elif job == "baseline":
        info.update(kind="2018 DenseNet, retrained",
                    framework="Keras 3 on the PyTorch backend as recorded; the saved weights scored on JAX and on PyTorch")
    final = find(job, "f/final/record.json")
    if final:
        rec = json.loads(final.read_text())
        write_json(out / "final" / "record.json", rec)
        from .tables import environment_of

        info["final_environment"] = environment_of(rec)
        log = find(job, "f/final/train_log.jsonl")   # may be in another copy than the record
        if log:
            copy_log(log, out / "final" / "train_log.jsonl")
    if model in ENCODERS and best:   # for the loss-curve plot
        log = find(job, f"f/round_{best['round']:02d}/train_log.jsonl")
        if log:
            copy_log(log, out / "search_runs" / f"round_{best['round']:02d}" / "train_log.jsonl")
    if job in READINGS and (out / "final" / "candidate.py").exists():
        write_json(out / "final" / "readings.json", READINGS[job])
        write_json(out / "final" / "seeds.json", SEEDS[job])
    elif (RUNS / job / "readings.json").exists() and (out / "final" / "candidate.py").exists():
        # hand-written entry of a later file search (search/run_code_job.py --final bestval)
        write_json(out / "final" / "readings.json", json.loads((RUNS / job / "readings.json").read_text()))
    if job in READINGS:
        shared_loader_files(job, out)
    info["later_stages"] = {stage: LATER_STAGES[stage][0] for stage in LATER_STAGES if later_stage(job, stage, out, numbers)}
    info["later_run_folders"] = {stage: f"runs/{job}/{LATER_STAGES[stage][1]}" for stage in info["later_stages"]}
    failed = {stage: f for stage in LATER_STAGES if (f := failed_later_run(job, stage, out))}
    if failed:
        info["failed_later_runs"] = failed
    early = RUNS / job / "premature_scored_by_accident.json"   # scores made before the search had ended
    if early.exists():
        try:
            kept = json.loads(early.read_text())
            write_json(out / "scored_early_by_accident.json", dict(kept, label=EARLY))
            info["scored_early_by_accident"] = "see scored_early_by_accident.json; in no table"
        except PermissionError:   # unreadable while the search is running
            info["scored_early_by_accident"] = "exists, not exported: the search is not over"
    env_file = RUNS / job / "environment.txt"
    info["environment"] = "pixi (lock hash in each record)" if env_file.exists() else "pre-pixi (cloud/requirements.txt)"
    write_json(out / "job.json", info)
    if (RUNS / job / "proposer").is_dir():   # search with the optimised proposer
        copy_proposer(RUNS / job / "proposer", out / "proposer")
    for name, record in second_records.items():
        write_json(out / name, record)
    if second_records:
        copy_log(second_log, out / "final_second_start" / "train_log.jsonl")
    if rows:
        (out / "candidates.jsonl").write_text("".join(scrub(json.dumps(r)) + "\n" for r in rows))
    ids = ids_read_of(job, rows)
    if ids:
        (out / "ids_read.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ids))
    export_program_search(job)   # variant A
    export_program_search(job, variant="B")
    for key in numbers:
        m = re.fullmatch(r"(\w+?)_test_rmse", key)
        record = find(job, f"test_{m.group(1)}/record.json") if m else None
        if record:
            write_json(out / "records" / f"test_{m.group(1)}.json", json.loads(record.read_text()))
            saved = record.parent / "checks.json"   # scores recomputed from the saved predictions
            if saved.exists():
                write_json(out / "records" / f"test_{m.group(1)}_checks.json", json.loads(saved.read_text()))
    return True


def main():
    if sys.argv[1:2] == ["program-search"]:   # works while the searches are running
        from . import program_tables

        jobs = sys.argv[2:] or sorted(p.parent.parent.name for p in RUNS.glob("*/program_search/candidates.jsonl")
                                      if p.parent.parent.name not in job_folders.LATER_JOBS)
        done = [job for job in jobs if export_program_search(job) | export_program_search(job, variant="B")]
        print(json.dumps({"program_search_jobs": done, "table": str(program_tables.build())}))
        return
    jobs = sys.argv[1:] or sorted(p.parent.name for p in RUNS.glob("*/state.json")
                                  if p.parent.name not in SKIP and p.parent.name not in job_folders.LATER_JOBS
                                  and not p.parent.name.endswith("-rehearsal")
                                  and not hand_notes(p.parent.name).get("part_of"))
    done = [job for job in jobs if export_job(job)]
    from . import gpu_time, stage_time

    gpu_time.write(done)
    stage_time.write(done)   # prompt stages of the model jobs, for the cost plan
    from . import predictions, tables   # from results/ alone

    kept = None
    if os.environ.get("GZ2_DIR"):   # the ids of the test split come from the labels
        absent = predictions.export(sys.argv[1:] or None)
        kept = {"prediction_files": len(predictions.manifest()), "not_kept": len(absent)}
    else:
        print("GZ2_DIR is not set: results/predictions/ not refreshed")
    tables.main()
    from . import program_tables

    program_tables.build()
    print(json.dumps({"jobs": len(done), **(kept or {})}))


if __name__ == "__main__":
    main()
