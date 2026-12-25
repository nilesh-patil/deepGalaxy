"""Analysis tables next to the result tables, written to ``results/tables/``.

    python -m search.analysis

Reads the job folders in ``results/jobs/``, the prediction arrays in ``results/predictions/`` and the test labels.
Tables that need labels keep their old files if ``GZ2_DIR`` is not set.

analysis_checks.csv         recorded RMSE of each final against that of its prediction file
bootstrap_adjacent.csv      paired bootstrap of neighbours in the test ranking, and of the best against the rest
final_breakdown.csv         each final by number of votes and by question
search_runs_config.csv      every search run with its config
loss_curves.csv             training loss by step
vlm_models.csv              settings of the vision-language finals
accepted_definition.csv     rows of candidates.csv whose ``accepted`` is not "a new best of the job"
later_runs_bootstrap.csv    the later runs against their controls
more_data_verdict.csv       whether more data helped, per job
later_curves_equal_gz2.csv  validation curves at equal numbers of Galaxy Zoo 2 images
analysis_missing.csv        what a table needed and was not kept

Finals are the two-hour runs (stage ``f``), the second start of qwen35-08b (``f_second_start``) and the three scored
weights of the baseline.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

from . import predictions
from . import job_folders

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")
TABLES = RESULTS / "tables"

N_RESAMPLES = 10_000
SEED = 0
CHUNK = 250                 # resamples drawn at a time
EXACT = 1e-9                # allowed gap between a stored array's RMSE and the recorded one
ROUNDED = 5e-5              # the most that rounding to 4 decimals can move the RMSE
CONSTANT_WITHIN = 0.002     # a search run this close to its constant-answer RMSE is "at the constant answer"
MAX_POINTS = 500

ACCEPTED_DEFINITION = (
    "accepted is set by the search driver when a run's score comes back. One run at a time "
    "(search/config_search.py): a run is accepted when it finished and its validation RMSE is strictly lower than the "
    "lowest validation RMSE of every earlier finished run of the job. Several runs at once (search/batch_search.py, "
    "search/code_search.py): the runs of one generation are scored together; only the finished run with the lowest "
    "validation RMSE of the generation can be accepted, and it is when that RMSE is strictly lower than the lowest of "
    "every finished run of the earlier generations. Every other run, and every failed run, is not accepted. So a run "
    "that beat every earlier generation but not the best run of its own generation is not accepted, although it set "
    "a new best in round order.")

def saved_check(job: str, stage: str) -> tuple[str, tuple] | None:
    """File under results/jobs/<job>/ and keys of the RMSE computed from a final's rounded prediction file."""
    if stage == "f":
        return "records/test_f_full_checks.json", ("rmse",)
    if stage == "f_second_start":
        return "records/second_start_checks_computed_from_saved_predictions.json", ("test", "rmse")
    if stage in PROMPT_ROWS:
        return f"records/test_{stage}_full_checks.json", ("rmse",)
    return None


# prompt stages with a full-test score; p is the winner of the program search, t the final of the text-route search
PROMPT_ROWS = ("o", "d", "b", "p", "t")


# helpers

def rel(path: Path | str) -> str:
    path = Path(path)
    if path.is_absolute() and path.resolve().is_relative_to(RESULTS.resolve()):
        return str(Path("results") / path.resolve().relative_to(RESULTS.resolve()))
    if path.is_absolute() and path.resolve().is_relative_to(REPO):
        return str(path.resolve().relative_to(REPO))
    return str(path)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def cell(v):
    """A CSV cell: numpy scalars as Python scalars, containers as sorted JSON."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, sort_keys=True)
    return "" if v is None else v


def write_csv(name: str, columns: list[str], rows: list[dict]) -> Path:
    path = TABLES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: cell(r.get(c)) for c in columns})
    print(f"wrote {rel(path)}: {len(rows)} rows")
    return path


MISSING: list[dict] = []
MISSING_COLUMNS = ["table", "job", "stage", "item", "reason", "source"]


def missing(table: str, job: str, stage: str, item: str, reason: str, source: str = ""):
    MISSING.append({"table": table, "job": job, "stage": stage, "item": item, "reason": reason, "source": source})


def jobs() -> dict[str, dict]:
    out = {}
    for f in job_folders.glob(RESULTS, "*/job.json"):
        out[f.parent.name] = json.loads(f.read_text())
    return out


# labels and scoring

def test_labels():
    """ids, targets (N, 30) and votes (N, 10) of the test split, sorted by id. None without GZ2_DIR."""
    from vlm import data

    if not os.environ.get("GZ2_DIR"):
        return None
    df = data.load_labels("test")
    ids = df["id_str"].tolist()
    if len(set(ids)) != len(ids):
        raise AssertionError("duplicate ids in the test split")
    order = np.argsort(np.array(ids, dtype=object), kind="stable")
    ids = [ids[i] for i in order]
    if ids != sorted(ids):
        raise AssertionError("test ids not sorted")
    targets = df[data.FRACTION_COLUMNS].to_numpy()[order].astype(np.float32)
    votes = df[data.VOTES_COLUMNS].to_numpy()[order].astype(np.int32)
    return ids, targets, votes


def scored_cells(pred: np.ndarray, targets: np.ndarray, votes: np.ndarray):
    """The rules of ``vlm.score.score``. Returns the filled and clipped predictions, the targets as float64, and masks
    of what is scored and of what has at least 10 votes."""
    from vlm.data import QUESTION_SLICES
    from vlm.score import _uniform_fallback

    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    pred = np.clip(np.where(np.isfinite(pred), pred, _uniform_fallback()[None, :]), 0.0, 1.0)
    asked = np.zeros(target.shape, dtype=bool)
    votes10 = np.zeros(target.shape, dtype=bool)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        asked[:, sl] = (votes[:, j] >= 1)[:, None]
        votes10[:, sl] = (votes[:, j] >= 10)[:, None]
    asked &= np.isfinite(target)
    votes10 &= asked
    return pred, target, asked, votes10


def per_galaxy(pred: np.ndarray, targets: np.ndarray, votes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Summed squared error and number of scored answers of each galaxy."""
    p, t, asked, _ = scored_cells(pred, targets, votes)
    sq = np.where(asked, (p - np.where(asked, t, 0.0)) ** 2, 0.0)
    return sq.sum(axis=1), asked.sum(axis=1).astype(np.float64)


def resampled_rmse(sq: np.ndarray, cells: np.ndarray, n: int = N_RESAMPLES, seed: int = SEED) -> np.ndarray:
    """RMSE of K predictions on ``n`` bootstrap resamples of the galaxies, as (K, n).

    ``sq`` is (K, N), the squared error summed per galaxy, ``cells`` the scored answers per galaxy. All rows share the
    draws. Each row gets its own product, because the last digits of one product over all rows depend on K."""
    sq = np.atleast_2d(np.asarray(sq, dtype=np.float64))
    k, size = sq.shape
    rng = np.random.default_rng(seed)
    out = np.empty((k, n))
    for start in range(0, n, CHUNK):
        m = min(CHUNK, n - start)
        idx = rng.integers(0, size, size=(m, size))
        counts = np.bincount((idx + (np.arange(m) * size)[:, None]).ravel(), minlength=m * size).reshape(m, size)
        counts = counts.astype(np.float64)
        drawn_cells = counts @ cells
        for row in range(k):
            out[row, start:start + m] = np.sqrt((counts @ sq[row]) / drawn_cells)
    return out


def paired_bootstrap(pred_a, pred_b, targets, votes, n: int = N_RESAMPLES, seed: int = SEED) -> dict:
    """Bootstrap of RMSE(a) - RMSE(b) with the same resampled galaxies for both. ``low`` and ``high`` are the 2.5 and
    97.5 percentiles, ``share_below_zero`` is the share of resamples in which a is better."""
    sa, ca = per_galaxy(pred_a, targets, votes)
    sb, cb = per_galaxy(pred_b, targets, votes)
    if not np.array_equal(ca, cb):
        raise AssertionError("scored cells differ between the two predictions")
    boot = resampled_rmse(np.stack([sa, sb]), ca, n, seed)
    return summarise(math.sqrt(sa.sum() / ca.sum()) - math.sqrt(sb.sum() / ca.sum()), boot[0] - boot[1])


def summarise(delta: float, deltas: np.ndarray) -> dict:
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {"delta": float(delta), "low": float(low), "high": float(high),
            "share_below_zero": float(np.mean(deltas < 0))}


# the finals

CHECK_COLUMNS = ["job", "stage", "prediction_file", "file_kind", "recorded_rmse", "file_rmse", "abs_diff_recorded",
                 "rmse_computed_from_saved_file_at_the_time", "abs_diff_saved_file", "rule", "passed", "source"]


def finals(info: dict[str, dict], labels) -> tuple[list[dict], list[dict]]:
    """The finals that have a prediction file, best first, and the rows of analysis_checks.csv.

    The module stops if a file does not match its record. ``npy`` files hold the scored array and must match within
    1e-9. ``jsonl`` files were rounded to 4 decimals after scoring. They must match the RMSE once computed from the
    rounded file within 1e-9 and the recorded one within 5e-5. Prompt stages are checked but are not finals."""
    from vlm.score import score

    ids, targets, votes = labels
    out, checks = [], []
    for job, j in info.items():
        for key, recorded in sorted((j.get("numbers") or {}).items()):
            m = re.fullmatch(r"(\w+?)_full_test_rmse", key)
            if not m or recorded is None:
                continue
            stage = m.group(1)
            if any(stage in (f"{s}_kept", f"{s}_last") for s in j.get("later_stages") or {}):
                continue   # they were chosen after these test scores were seen and have their own tables
            src, file = f"results/jobs/{job}/job.json", predictions.shown(job, stage, "test")
            if not predictions.have(job, stage, "test") and stage in PROMPT_ROWS:
                raise AssertionError(f"{job} {stage}: a full-test score is recorded but its prediction file is not stored")
            if not predictions.have(job, stage, "test"):
                missing("bootstrap_adjacent.csv, final_breakdown.csv", job, stage, "per-galaxy full-test predictions",
                        "no kept prediction file for this final", file)
                continue
            pred, kind = predictions.load(job, stage, "test"), predictions.source_kind(job, stage, "test")
            got = score(pred, targets, votes)["rmse"]
            row = {"job": job, "stage": stage, "prediction_file": file, "file_kind": kind,
                   "recorded_rmse": recorded, "file_rmse": got, "abs_diff_recorded": abs(got - recorded)}
            if kind == "npy":
                row["rule"] = f"|file - recorded| <= {EXACT}"
                ok = abs(got - recorded) <= EXACT
                row["source"] = f"{src}; {file}"
            else:
                check_path, keys = saved_check(job, stage)
                saved = json.loads((RESULTS / "jobs" / job / check_path).read_text())
                for k in keys:
                    saved = saved[k]
                row.update(rmse_computed_from_saved_file_at_the_time=saved, abs_diff_saved_file=abs(got - saved),
                           rule=f"|file - saved-file check| <= {EXACT} and |file - recorded| <= {ROUNDED} (4-decimal file)")
                ok = abs(got - saved) <= EXACT and abs(got - recorded) <= ROUNDED
                row["source"] = f"{src}; {file}; results/jobs/{job}/{check_path}"
            row["passed"] = bool(ok)
            checks.append(row)
            if not ok:
                raise AssertionError(f"{job} {stage}: file RMSE {got!r} does not reproduce the recorded {recorded!r}")
            if stage in PROMPT_ROWS:
                continue
            out.append({"job": job, "stage": stage, "recorded": recorded, "rmse": got, "pred": pred, "file": file})
    out.sort(key=lambda f: (f["rmse"], f["job"], f["stage"]))
    return out, checks


# bootstrap

BOOT_COLUMNS = ["comparison", "rank_a", "job_a", "stage_a", "rank_b", "job_b", "stage_b", "rmse_a", "rmse_b", "delta",
                "low", "high", "share_below_zero", "interval_excludes_zero", "n_resamples", "seed", "source"]


def bootstrap_table(fin: list[dict], labels) -> list[dict]:
    """Rows of bootstrap_adjacent.csv. ``a`` is the better-ranked final, ``delta`` is rmse_a - rmse_b."""
    _, targets, votes = labels
    sums = [per_galaxy(f["pred"], targets, votes) for f in fin]
    cells = sums[0][1]
    if any(not np.array_equal(c, cells) for _, c in sums):
        raise AssertionError("scored cells differ between finals")
    sq = np.stack([s for s, _ in sums])
    point = np.sqrt(sq.sum(axis=1) / cells.sum())
    for f, p in zip(fin, point):   # must give the scorer's RMSE
        if abs(p - f["rmse"]) > 1e-12:
            raise AssertionError(f"{f['job']} {f['stage']}: per-galaxy sums give {p!r}, the scorer {f['rmse']!r}")
    boot = resampled_rmse(sq, cells)
    pairs = [("adjacent", i, i + 1) for i in range(len(fin) - 1)] + [("vs_best", 0, i) for i in range(1, len(fin))]
    rows = []
    for comparison, a, b in pairs:
        s = summarise(point[a] - point[b], boot[a] - boot[b])
        rows.append({"comparison": comparison, "rank_a": a + 1, "job_a": fin[a]["job"], "stage_a": fin[a]["stage"],
                     "rank_b": b + 1, "job_b": fin[b]["job"], "stage_b": fin[b]["stage"],
                     "rmse_a": float(point[a]), "rmse_b": float(point[b]), **s,
                     "interval_excludes_zero": bool(s["high"] < 0 or s["low"] > 0),
                     "n_resamples": N_RESAMPLES, "seed": SEED, "source": f"{fin[a]['file']}; {fin[b]['file']}"})
    if len(fin) > 1:   # same resamples, so the same numbers
        again = paired_bootstrap(fin[0]["pred"], fin[1]["pred"], targets, votes)
        if any(abs(again[k] - rows[0][k]) > 1e-12 for k in again):
            raise AssertionError("paired_bootstrap disagrees with the table")
    return rows


# breakdown

BREAKDOWN_COLUMNS = ["job", "stage", "scope", "n_galaxies", "n_cells", "rmse", "brier_top_answer",
                     "mean_top_answer_fraction", "top_answer_agreement", "source"]


def breakdown_table(fin: list[dict], labels) -> list[dict]:
    """Rows of final_breakdown.csv: RMSE over everything scored, by number of votes and by question.

    Question rows also rate the top answer. p is the highest predicted fraction (not renormalised) and y is 1 if the
    volunteers have the same top answer. ``brier_top_answer`` is the mean of (p - y)^2, ``mean_top_answer_fraction``
    the mean of p and ``top_answer_agreement`` the mean of y."""
    from vlm.data import QUESTION_SLICES
    from vlm.score import score

    _, targets, votes = labels
    rows = []
    for f in fin:
        p, t, asked, votes10 = scored_cells(f["pred"], targets, votes)
        sq = np.where(asked, (p - np.where(asked, t, 0.0)) ** 2, 0.0)
        official = score(f["pred"], targets, votes)
        base = {"job": f["job"], "stage": f["stage"], "source": f["file"]}
        for scope, mask in (("all", asked), ("votes_ge_10", votes10), ("votes_lt_10", asked & ~votes10)):
            n = int(mask.sum())
            rmse = math.sqrt(sq[mask].sum() / n) if n else None
            rows.append(dict(base, scope=scope, n_galaxies=int(mask.any(axis=1).sum()), n_cells=n, rmse=rmse))
        if rows[-3]["rmse"] != official["rmse"] or rows[-2]["rmse"] != official["rmse_votes10"]:
            raise AssertionError(f"{f['job']} {f['stage']}: breakdown disagrees with the scorer")
        for q, sl in QUESTION_SLICES.items():
            m = asked[:, sl]
            rows_q = m[:, 0]
            n = int(m.sum())
            rmse = math.sqrt(sq[:, sl][m].sum() / n) if n else None
            if rmse != official["rmse_per_question"][q] and not (rmse is None and math.isnan(official["rmse_per_question"][q])):
                raise AssertionError(f"{f['job']} {f['stage']} {q}: per-question RMSE disagrees with the scorer")
            pq, tq = p[rows_q][:, sl], t[rows_q][:, sl]
            top = pq.argmax(axis=1)
            conf = pq[np.arange(len(top)), top]
            hit = (top == tq.argmax(axis=1)).astype(np.float64)
            rows.append(dict(base, scope=q, n_galaxies=int(rows_q.sum()), n_cells=n, rmse=rmse,
                             brier_top_answer=float(np.mean((conf - hit) ** 2)) if len(top) else None,
                             mean_top_answer_fraction=float(conf.mean()) if len(top) else None,
                             top_answer_agreement=float(hit.mean()) if len(top) else None))
    return rows


# search runs with their configs

SEARCH_FIXED = ["job", "round", "generation", "state", "val_rmse", "rmse_constant", "abs_gap_to_constant",
                "at_constant_answer", "mean_answer_correlation", "share_identical", "answers_never_changing",
                "accepted", "route", "images_seen", "steps", "train_seconds", "n_missing", "four_bit"]
# recorded in place of a config by file searches and encoder jobs
RUN_FIELDS = ["family", "category", "pretrained", "input_px", "params", "params_total", "trainable_params",
              "encoder_training", "backend", "framework", "tokens_per_image", "sequence_length", "formulation_input",
              "formulation_output", "output_rule", "layer_types", "attention_layers", "convolution_layers"]


def flatten(d: dict, prefix: str = "config.") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def search_table(info: dict[str, dict]) -> tuple[list[str], list[dict]]:
    """Columns and rows of search_runs_config.csv. Configs are flattened into ``config.<key>`` columns, nested keys
    joined with dots."""
    rows, config_keys = [], set()
    for job, j in info.items():
        for label, sub in ((job, "candidates.jsonl"), (f"{job} (old rules)", "old_rules/candidates.jsonl")):
            path = RESULTS / "jobs" / job / sub
            for r in read_rows(path):
                chk = r.get("val_checks") or {}
                const, val = chk.get("rmse_constant"), r.get("val_rmse")
                gap = abs(val - const) if val is not None and const is not None else None
                row = {"job": label, "round": r.get("round"), "generation": r.get("generation", r.get("round")),
                       "state": r.get("state"), "val_rmse": val, "rmse_constant": const, "abs_gap_to_constant": gap,
                       "at_constant_answer": None if gap is None else bool(gap <= CONSTANT_WITHIN),
                       "mean_answer_correlation": chk.get("mean_answer_correlation"),
                       "share_identical": chk.get("share_identical"),
                       "answers_never_changing": chk.get("answers_never_changing"),
                       "accepted": r.get("accepted"), "route": r.get("route"), "images_seen": r.get("images_seen"),
                       "steps": r.get("steps"), "train_seconds": r.get("train_seconds"), "n_missing": r.get("n_missing"),
                       "four_bit": j.get("four_bit"), "source": f"results/jobs/{job}/{sub}; results/jobs/{job}/job.json"}
                row.update({k: r.get(k) for k in RUN_FIELDS})
                if isinstance(r.get("config"), dict):
                    flat = flatten(r["config"])
                    config_keys |= set(flat)
                    row.update(flat)
                if val is not None and r.get("state") == "done" and const is None:
                    missing("search_runs_config.csv", label, f"round {r.get('round')}", "constant-answer checks",
                            "the run's row holds no val_checks", f"results/jobs/{job}/{sub}")
                rows.append(row)
    columns = SEARCH_FIXED + RUN_FIELDS + sorted(config_keys) + ["source"]
    return columns, rows


# loss curves

LOSS_COLUMNS = ["curve", "job", "run", "step", "elapsed_seconds", "images", "images_from", "loss", "rows_in_log",
                "every_kth_row", "source"]


def best_search_round(job: str) -> int | None:
    done = [r for r in read_rows(RESULTS / "jobs" / job / "candidates.jsonl")
            if r.get("state") == "done" and r.get("val_rmse") is not None]
    return min(done, key=lambda r: (r["val_rmse"], r["round"]))["round"] if done else None


def loss_table() -> list[dict]:
    """Rows of loss_curves.csv, at most about 500 per log. The model jobs log the mean loss of the last 10 batches and
    no image count (``images`` is step x images per step), the searched files a running value of their own."""
    dinov3 = best_search_round("enc-dinov3")
    # curve, job, run, training log, and the record if the log has no image count, all under results/jobs/<job>/
    curves = [
        ("qwen35-08b two-hour run, first start", "qwen35-08b", "f (first start)", "final/train_log.jsonl", "final/record.json"),
        ("qwen35-08b two-hour run, second start", "qwen35-08b", "f_second_start",
         "final_second_start/train_log.jsonl", "final_second_start/record.json"),
        (f"enc-dinov3 best search run (round {dinov3})", "enc-dinov3", f"search round {dinov3}",
         f"search_runs/round_{dinov3:02d}/train_log.jsonl", None),
        ("enc-dinov3 two-hour run", "enc-dinov3", "f", "final/train_log.jsonl", None),
        ("cnn-search two-hour run", "cnn-search", "f", "final/train_log.jsonl", None),
        ("tf-search two-hour run", "tf-search", "f", "final/train_log.jsonl", None),
    ]
    for job, j in jobs().items():
        for stage, folder in (j.get("later_stages") or {}).items():
            curves.append((f"{job} {stage}", job, stage, f"{folder}/train_log.jsonl", None))
    rows = []
    for name, job, run, log, record in curves:
        folder, log = RESULTS / "jobs" / job, f"results/jobs/{job}/{log}"
        record = f"results/jobs/{job}/{record}" if record else None
        lines = read_rows(folder / log.split("/", 3)[3])
        if not lines:
            missing("loss_curves.csv", job, run, "training log", "not kept", log)
            continue
        k = max(1, math.ceil(len(lines) / MAX_POINTS))
        keep = list(range(0, len(lines), k))
        if keep[-1] != len(lines) - 1:
            keep.append(len(lines) - 1)
        per_step, source = None, log
        if any("images" not in r for r in lines):
            if record is None or not (folder / record.split("/", 3)[3]).exists():
                missing("loss_curves.csv", job, run, "images", "the log has no image count and no record was kept", log)
            else:
                rec = json.loads((folder / record.split("/", 3)[3]).read_text())
                if rec["images_seen"] % rec["steps"]:
                    raise AssertionError(f"{record}: images_seen is not a multiple of steps")
                per_step, source = rec["images_seen"] // rec["steps"], f"{log}; {record}"
        for i in keep:
            r = lines[i]
            images, how = r.get("images"), "logged"
            if images is None:
                images = r["step"] * per_step if per_step else None
                how = f"step x {per_step} (record: images_seen / steps)" if per_step else ""
            rows.append({"curve": name, "job": job, "run": run, "step": r["step"], "elapsed_seconds": r["elapsed"],
                         "images": images, "images_from": how, "loss": r["loss"], "rows_in_log": len(lines),
                         "every_kth_row": k, "source": source})
    return rows


# vision-language models

VLM_COLUMNS = ["job", "model", "model_repo", "stage", "vision_tower", "vision_tower_parameters", "route",
               "image_size", "processor_kwargs", "image_tokens_per_image", "sequence_length", "train_vision",
               "lora_rank", "lora_layers", "batch_size", "trainable_parameters", "images_seen", "steps",
               "train_seconds", "model_parameters", "four_bit", "source"]


def vlm_table(info: dict[str, dict]) -> list[dict]:
    rows = []
    for job, j in info.items():
        if j.get("kind") != "model job":
            continue
        for stage, sub in (("f", "final/record.json"), ("f_second_start", "final_second_start/record.json")):
            path = RESULTS / "jobs" / job / sub
            if not path.exists():
                if stage == "f":
                    missing("vlm_models.csv", job, stage, "two-hour run record", "not kept", rel(path))
                continue
            rec = json.loads(path.read_text())
            cfg = rec.get("config") or {}
            rows.append({"job": job, "model": j.get("model"), "model_repo": j.get("model_repo"), "stage": stage,
                         "vision_tower": None, "vision_tower_parameters": None, "route": cfg.get("route"),
                         "image_size": cfg.get("image_size"), "processor_kwargs": cfg.get("processor_kwargs"),
                         "image_tokens_per_image": None, "sequence_length": rec.get("sequence_length"),
                         "train_vision": cfg.get("train_vision"), "lora_rank": cfg.get("lora_rank"),
                         "lora_layers": cfg.get("lora_layers"), "batch_size": cfg.get("batch_size"),
                         "trainable_parameters": rec.get("trainable_params"), "images_seen": rec.get("images_seen"),
                         "steps": rec.get("steps"), "train_seconds": rec.get("train_seconds"),
                         "model_parameters": j.get("model_params"), "four_bit": j.get("four_bit"),
                         "source": f"results/jobs/{job}/{sub}; results/jobs/{job}/job.json"})
            for item in ("vision tower name", "vision tower parameters", "image tokens per image"):
                missing("vlm_models.csv", job, stage, item,
                        "no kept record, config or log holds it (the record's sequence_length counts the image "
                        "tokens and the prompt together)", f"results/jobs/{job}/{sub}")
    return rows


# the accepted column

ACCEPTED_COLUMNS = ["job", "round", "generation", "state", "val_rmse", "accepted", "new_best_in_round_order",
                    "best_val_rmse_of_earlier_rounds", "best_val_rmse_of_earlier_generations",
                    "lowest_round_of_generation", "lowest_val_rmse_of_generation", "why", "source"]


def as_float(s: str):
    return float(s) if s not in ("", None) else None


def accepted_table() -> list[dict]:
    path = TABLES / "candidates.csv"
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for job in sorted({r["job"] for r in rows}):
        mine = sorted((r for r in rows if r["job"] == job), key=lambda r: int(r["round"]))
        done = [r for r in mine if r["state"] == "done" and as_float(r["val_rmse"]) is not None]
        for r in mine:
            rnd, gen, val = int(r["round"]), int(r["generation"]), as_float(r["val_rmse"])
            before = [as_float(x["val_rmse"]) for x in done if int(x["round"]) < rnd]
            earlier_gen = [as_float(x["val_rmse"]) for x in done if int(x["generation"]) < gen]
            same_gen = [x for x in done if int(x["generation"]) == gen]
            new_best = r["state"] == "done" and val is not None and (not before or val < min(before))
            accepted = r["accepted"] == "True"
            if accepted == new_best:
                continue
            low = min(same_gen, key=lambda x: (as_float(x["val_rmse"]), int(x["round"]))) if same_gen else None
            if not accepted and low is not None and int(low["round"]) != rnd:
                why = (f"lower than every earlier round, but round {low['round']} of the same generation scored lower; "
                       "only the lowest run of a generation can be accepted")
            else:
                why = "not explained by the rule; see the job's candidates.jsonl"
            out.append({"job": job, "round": rnd, "generation": gen, "state": r["state"], "val_rmse": val,
                        "accepted": accepted, "new_best_in_round_order": new_best,
                        "best_val_rmse_of_earlier_rounds": min(before) if before else None,
                        "best_val_rmse_of_earlier_generations": min(earlier_gen) if earlier_gen else None,
                        "lowest_round_of_generation": int(low["round"]) if low else None,
                        "lowest_val_rmse_of_generation": as_float(low["val_rmse"]) if low else None,
                        "why": why, "source": "results/tables/candidates.csv"})
    return out


# the later runs

LATER_COLUMNS = ["job", "seed", "role", "comparison", "weights", "stage_a", "stage_b", "rmse_a", "rmse_b", "delta", "low", "high",
                 "share_below_zero", "interval_below_zero", "n_resamples", "seed_of_resampling", "note", "source"]
VERDICT_COLUMNS = ["job", "delta_seed0", "low_seed0", "high_seed0", "delta_seed1", "low_seed1", "high_seed1", "verdict", "rule", "source"]
CURVE_COLUMNS = ["job", "seed", "stage", "control", "reading", "minute", "images_seen_gz2", "val_pool_rmse",
                 "control_val_pool_rmse_at_the_same_gz2_images", "difference", "note", "source"]
WEIGHT_FILES = {"kept": "best_on_val_pool", "last": "last"}
LATER_NOTE = ("these runs were chosen after the first finals' test scores were seen; a more-data run differs from its control in the "
              "training data and in the extra output heads")
VERDICT_RULE = ("'more data with extra heads helped' = the interval of shared_f_moredata_all - shared_f_bestval (full test, kept "
                "weights, same seed, both on the shared loader) lies entirely below zero for both seeds; anything else is 'not shown'")


def later_finals(info: dict[str, dict], labels) -> tuple[dict, list[dict]]:
    """Scored weights of the later runs with their checked predictions, as {(job, stage, which): dict}. If the last
    reading was the best, the stored file of ``last`` points at ``kept``."""
    from vlm.score import score

    ids, targets, votes = labels
    out, checks = {}, []
    for job, j in info.items():
        for stage in j.get("later_stages") or {}:
            for which in WEIGHT_FILES:
                recorded = (j.get("numbers") or {}).get(f"{stage}_{which}_full_test_rmse")
                if recorded is None:
                    continue
                name, file = f"{stage}_{which}", predictions.shown(job, f"{stage}_{which}", "test")
                if not predictions.have(job, name, "test"):
                    missing("later_runs_bootstrap.csv", job, name, "per-galaxy full-test predictions",
                            "no kept prediction file for these weights", file)
                    continue
                pred = predictions.load(job, name, "test")
                got = score(pred, targets, votes)["rmse"]
                ok = abs(got - recorded) <= EXACT
                checks.append({"job": job, "stage": name, "prediction_file": file, "file_kind": predictions.source_kind(job, name, "test"),
                               "recorded_rmse": recorded, "file_rmse": got, "abs_diff_recorded": abs(got - recorded),
                               "rule": f"|file - recorded| <= {EXACT}", "passed": bool(ok),
                               "source": f"results/jobs/{job}/job.json; {file}"})
                if not ok:
                    raise AssertionError(f"{job} {stage} {which}: file RMSE {got!r} does not reproduce the recorded {recorded!r}")
                out[(job, stage, which)] = {"rmse": got, "pred": pred, "file": file}
    return out, checks


def later_bootstrap(fin: dict, labels) -> tuple[list[dict], list[dict]]:
    """The comparisons named in results/protocol_phase3.md, and the verdict per job."""
    _, targets, votes = labels
    rows, verdicts = [], []
    for job in sorted({k[0] for k in fin}):
        primary = {}
        for seed, suffix in ((0, ""), (1, "_seed1")):
            control = f"shared_f_bestval{suffix}"
            for data, role in (("all", "primary"), ("desi", "secondary")):
                treatment = f"shared_f_moredata_{data}{suffix}"
                for which in WEIGHT_FILES:
                    a, b = fin.get((job, treatment, which)), fin.get((job, control, which))
                    if not a or not b:
                        continue
                    s = paired_bootstrap(a["pred"], b["pred"], targets, votes)
                    this = role if which == "kept" else "secondary"
                    rows.append({"job": job, "seed": seed, "role": this, "comparison": f"{treatment} - {control}", "weights": which,
                                 "stage_a": treatment, "stage_b": control, "rmse_a": a["rmse"], "rmse_b": b["rmse"], **s,
                                 "interval_below_zero": bool(s["high"] < 0), "n_resamples": N_RESAMPLES, "seed_of_resampling": SEED,
                                 "note": LATER_NOTE, "source": f"{a['file']}; {b['file']}"})
                    if this == "primary":
                        primary[seed] = rows[-1]
        if set(primary) == {0, 1}:
            helped = all(primary[s]["interval_below_zero"] for s in (0, 1))
            verdicts.append({"job": job, **{f"{k}_seed{s}": primary[s][k] for s in (0, 1) for k in ("delta", "low", "high")},
                             "verdict": "more data with extra heads helped" if helped else "not shown", "rule": VERDICT_RULE,
                             "source": "; ".join(primary[s]["source"] for s in (0, 1))})
    return rows, verdicts


def curves_at_equal_gz2_images() -> list[dict]:
    """Validation readings of the more-data runs next to the control's RMSE at the same number of Galaxy Zoo 2 images,
    interpolated between its readings."""
    rows = read_rows_csv(TABLES / "readings.csv")
    curves: dict[tuple, list[dict]] = {}
    for r in rows:
        curves.setdefault((r["job"], r["stage"]), []).append(r)
    out = []
    for (job, stage), curve in sorted(curves.items()):
        if "moredata" not in stage:
            continue
        suffix = "_seed1" if stage.endswith("_seed1") else ""
        control = curves.get((job, f"shared_f_bestval{suffix}"))
        if not control:
            continue
        cx = np.array([float(c["images_seen_gz2"]) for c in control])
        cy = np.array([float(c["val_pool_rmse"]) for c in control])
        keep = np.concatenate([[True], np.diff(cx) > 0])   # the last reading can repeat the one before it
        cx, cy = cx[keep], cy[keep]
        for r in curve:
            g = float(r["images_seen_gz2"])
            inside = cx[0] <= g <= cx[-1]
            at = float(np.interp(g, cx, cy)) if inside else None
            out.append({"job": job, "seed": r["seed"], "stage": stage, "control": f"shared_f_bestval{suffix}", "reading": r["reading"],
                        "minute": r["minute"], "images_seen_gz2": int(g), "val_pool_rmse": float(r["val_pool_rmse"]),
                        "control_val_pool_rmse_at_the_same_gz2_images": at,
                        "difference": None if at is None else float(r["val_pool_rmse"]) - at,
                        "note": "validation data: describes the curves, is not a result" + ("" if inside else "; outside the control's readings"),
                        "source": "results/tables/readings.csv"})
    return out


def read_rows_csv(path: Path) -> list[dict]:
    import csv

    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    info = jobs()
    write_csv("search_runs_config.csv", *search_table(info))
    write_csv("accepted_definition.csv", ACCEPTED_COLUMNS, accepted_table())
    write_csv("vlm_models.csv", VLM_COLUMNS, vlm_table(info))
    write_csv("loss_curves.csv", LOSS_COLUMNS, loss_table())

    labels = test_labels()
    if labels is None or not predictions.manifest():
        why = "GZ2_DIR is not set (the test labels are needed)" if labels is None else "no prediction files under results/predictions/"
        tables = ("analysis_checks.csv", "bootstrap_adjacent.csv", "final_breakdown.csv", "later_runs_bootstrap.csv", "more_data_verdict.csv")
        print(f"{why}: {', '.join(tables)} not rebuilt, existing files left")
        for t in tables:
            missing(t, "", "", "inputs", f"{why}; table not rebuilt", "results/predictions/")
    else:
        if labels[0] != predictions.ids("test"):
            raise AssertionError("the ids of results/predictions/ids/test.npz are not the test split's ids in the labels' order")
        fin, checks = finals(info, labels)
        later, later_checks = later_finals(info, labels)
        write_csv("analysis_checks.csv", CHECK_COLUMNS, checks + later_checks)
        comparisons, verdicts = later_bootstrap(later, labels)
        write_csv("later_runs_bootstrap.csv", LATER_COLUMNS, comparisons)
        write_csv("more_data_verdict.csv", VERDICT_COLUMNS, verdicts)
        write_csv("bootstrap_adjacent.csv", BOOT_COLUMNS, bootstrap_table(fin, labels))
        write_csv("final_breakdown.csv", BREAKDOWN_COLUMNS, breakdown_table(fin, labels))
    write_csv("later_curves_equal_gz2.csv", CURVE_COLUMNS, curves_at_equal_gz2_images())
    write_csv("analysis_missing.csv", MISSING_COLUMNS,
              sorted(MISSING, key=lambda m: (m["table"], m["job"], m["stage"], m["item"])))


if __name__ == "__main__":
    sys.exit(main())
