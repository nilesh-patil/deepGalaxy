"""One table over all approaches: ``results/tables/approaches.csv``, with ``approach_summary.csv`` per approach.

    python -m search.approaches        (GZ2_DIR must point at the dataset, the top-answer columns need the labels)

``approaches.csv`` has a row for every stage of every job in ``stages.csv``, for the winners of the program searches,
and for the rows of ``posttraining.csv``. The kept and the last weights of a later run are two rows. The approaches are
numbered in ``APPROACHES``, and ``docs/reference/analyses.md`` explains the columns. Empty cells were not scored or not
recorded, and the note columns say why.

Reads ``stages.csv``, ``candidates.csv`` and ``posttraining.csv`` in ``results/tables/``, the records in
``results/jobs/`` and the predictions in ``results/predictions/``.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np

from . import predictions
from . import job_folders

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")
TABLES = RESULTS / "tables"
APPROACHES = {1: "plain prompt (stage o)", 2: "DSPy-optimised prompt (stage d)",
              3: "DSPy program found by the search (variant A)", 4: "DSPy prompt on a trained adapter (stage b)",
              5: "text route trained, adapter and program searched together (variant B)",
              6: "the retrained 2018 network", 7: "transformer search", 8: "CNN search", 9: "image encoder + head",
              10: "fine-tuned vision-language model + head", 11: "post-training steps on runs that already exist"}
POSTTRAINING = 11
JOB_APPROACH = {"baseline": 6, "tf-search": 7, "cnn-search": 8,
                "tf-search-repeat": 7, "tf-search-dspy": 7, "cnn-search-repeat": 8, "cnn-search-dspy": 8}
PROGRAM_ROWS = {"p": 3, "t": 5}   # stage of the program searches -> approach
SUPERSEDED_STAGES = {"p_superseded": "p", "t_superseded": "t"}   # winners from before a search was reopened
PROGRAM_STAGES = (*PROGRAM_ROWS, *SUPERSEDED_STAGES)
SUPERSEDED_MARK = "superseded: winner before the search was reopened"
NOT_SCORED_YET = "not scored yet"
# the repeated file searches, variant C of results/protocol_dspy_autoresearch.md
SEARCH_VARIANTS = {"tf-search-repeat": "repeat, plain proposer", "cnn-search-repeat": "repeat, plain proposer",
                   "tf-search-dspy": "DSPy-optimised proposer", "cnn-search-dspy": "DSPy-optimised proposer"}
ENCODER_KIND, MODEL_KIND = "image encoder with a regression head", "model job"
CONSTANT_WITHIN = 0.002      # as at_constant_answer in search_runs_config.csv
MIN_VOTES = 10               # votes a question needs before its top answer is compared
EXACT, ROUNDED = 1e-9, 5e-5  # tolerance on the recorded RMSE for float32 arrays, and for text files with 4 decimals
VAL_300 = "the first 300 galaxies of the validation pool"
VAL_POOL = "the validation pool of 2,000"
COLLAPSED_RULE = (f"|RMSE - rmse_constant| <= {CONSTANT_WITHIN} on the test subset (on validation where the row has no test-subset "
                  "score); rmse_constant is the records' check: the RMSE of the same predictions with each answer replaced by its "
                  "own mean over the galaxies")
TOP_ANSWER = (f"per question, over the galaxies where it got at least {MIN_VOTES} votes: the answer with the largest predicted "
              "fraction (after the scorer's fill of unparsed values and clip to [0, 1]) against the answer most volunteers chose; "
              "accuracy = share equal; F1 per answer, macro-F1 = their unweighted mean over the answers that occur as a predicted "
              "or a true top answer; both then averaged, unweighted, over the questions")
NO_STAGE_CLOCK = ("no start and end of this stage on its VM was recorded (the stages of a job ran one after another on its VMs, "
                  "search runs on up to four at once); the hours of the job's VMs, all stages together, are in job_vm_hours")
COLUMNS = ["approach", "order", "job", "model", "stage", "variant", "val_rmse", "validation_set", "test_subset_rmse", "test_rmse",
           "constant_answer_rmse", "unparsed_values", "collapsed_to_constant",
           "top_answer_accuracy_test_subset", "top_answer_macro_f1_test_subset", "top_answer_accuracy_test", "top_answer_macro_f1_test",
           "top_answer_note", "gpu_hours", "gpu_hours_note", "job_vm_hours", "job_vm_hours_note", "train_seconds",
           "images_seen", "parameters", "trainable_parameters", "decided_after_test_scores_seen", "note", "source"]
SUMMARY_COLUMNS = ["approach", "order", "rows", "rows_with_test_subset_rmse", "best_test_subset_rmse", "best_test_subset_row",
                   "median_test_subset_rmse", "worst_test_subset_rmse", "rows_with_test_rmse", "best_test_rmse", "best_test_row",
                   "gpu_hours_known_total", "rows_with_gpu_hours", "rows_without_gpu_hours", "gpu_hours_note",
                   "collapsed_to_constant_rows", "collapsed_rule", "note"]
STAGE_ORDER = ["o", "d", "p", "p_superseded", "b", "t", "t_superseded", "as_trained_best", "as_trained_final", "recomputed_bn_best", "recomputed_bn_final",
               "linear_probe", "f20", "f", "f_second_start"]
BASELINE_VARIANTS = {
    "as_trained_best": "as trained, the step with the lowest validation RMSE",
    "as_trained_final": "as trained, the last step",
    "recomputed_bn_best": "batch-norm statistics recomputed, the step with the lowest validation RMSE",
    "recomputed_bn_final": "batch-norm statistics recomputed, the last step"}


# top-answer columns

def top_answer_metrics(pred: np.ndarray, targets: np.ndarray, votes: np.ndarray) -> dict:
    """Accuracy and macro-F1 of the top answer, averaged over the questions.

    A question counts the galaxies with at least ``MIN_VOTES`` votes on it. Predictions go through the scorer's fill and
    clip, and ties go to the first answer on both sides. Macro-F1 averages over the answers that occur as a predicted or
    true top answer.
    """
    from vlm.data import QUESTION_SLICES

    from .analysis import scored_cells

    p, t, _, _ = scored_cells(pred, targets, votes)
    per_question = {}
    for j, (q, sl) in enumerate(QUESTION_SLICES.items()):
        rows = (np.asarray(votes)[:, j] >= MIN_VOTES) & np.isfinite(t[:, sl]).all(axis=1)
        if not rows.any():
            continue
        top, true = p[rows][:, sl].argmax(axis=1), t[rows][:, sl].argmax(axis=1)
        f1 = []
        for a in sorted(set(top.tolist()) | set(true.tolist())):
            tp = int(((top == a) & (true == a)).sum())
            fp, fn = int(((top == a) & (true != a)).sum()), int(((top != a) & (true == a)).sum())
            f1.append(2 * tp / (2 * tp + fp + fn))
        per_question[q] = {"n": int(rows.sum()), "accuracy": float((top == true).mean()), "macro_f1": float(np.mean(f1))}
    if not per_question:
        return {"accuracy": None, "macro_f1": None, "questions": 0, "per_question": {}}
    return {"accuracy": float(np.mean([v["accuracy"] for v in per_question.values()])),
            "macro_f1": float(np.mean([v["macro_f1"] for v in per_question.values()])),
            "questions": len(per_question), "per_question": per_question}


def metric_columns(job: str, stage: str, recorded: dict, labels) -> dict:
    """Top-answer columns, only from stored predictions that reproduce the recorded RMSE."""
    if labels is None:
        return {}
    from vlm.score import score

    ids, targets, votes = labels
    place = {g: i for i, g in enumerate(ids)}
    out, notes = {}, []
    for split, key in (("test_subset", "test_subset"), ("test", "test")):
        if recorded.get(split) is None:
            continue
        if not predictions.have(job, stage, split):
            notes.append(f"{split}: no prediction file was kept")
            continue
        pred = predictions.load(job, stage, split)
        rows = np.array([place[g] for g in predictions.ids(split)])
        t, v = targets[rows], votes[rows]
        got, allowed = score(pred, t, v)["rmse"], EXACT if predictions.source_kind(job, stage, split) == "npy" else ROUNDED
        if abs(got - recorded[split]) > allowed:
            notes.append(f"{split}: the stored file scores {got!r}, the record says {recorded[split]!r}; not used")
            continue
        m = top_answer_metrics(pred, t, v)
        out[f"top_answer_accuracy_{key}"], out[f"top_answer_macro_f1_{key}"] = m["accuracy"], m["macro_f1"]
    if any(k.startswith("top_answer_accuracy") for k in out):
        notes.insert(0, TOP_ANSWER)
    out["top_answer_note"] = "; ".join(notes)
    return out


# records

def as_float(text):
    return float(text) if text not in ("", None) else None


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def approach_of(job: str, kind: str, stage: str) -> int | None:
    if job in JOB_APPROACH:
        return JOB_APPROACH[job]
    if kind == ENCODER_KIND:
        return 9
    if kind == MODEL_KIND:
        return {"o": 1, "d": 2, "b": 4}.get(stage, 10)
    return None


def later_of(stage: str, info: dict) -> tuple[str, str] | None:
    """(stage of the run, "kept" or "last") when the row belongs to a later run."""
    for base in info.get("later_stages") or {}:
        for which in ("kept", "last"):
            if stage == f"{base}_{which}":
                return base, which
    return None


def variant_of(job: str, stage: str, info: dict, collapsed) -> str:
    if job in SEARCH_VARIANTS:
        return f"{SEARCH_VARIANTS[job]}: " + plain_variant(job, stage, info, collapsed)
    return plain_variant(job, stage, info, collapsed)


def plain_variant(job: str, stage: str, info: dict, collapsed) -> str:
    numbers, later = info.get("numbers") or {}, later_of(stage, info)
    if later:
        base, which = later
        data = str(numbers.get(f"{base}_training_data") or "")
        more = ("more training data (Galaxy Zoo 2 + DESI + Hubble + CANDELS)" if "Hubble" in data
                else "more training data (Galaxy Zoo 2 + DESI)" if "DESI" in data else None)
        shared = base.startswith("shared_")
        what = more or ("best-validation rerun (the control of the more-data runs)" if shared else "best-validation rerun")
        same = which == "last" and numbers.get(f"{base}_last_reading") is not None \
            and numbers.get(f"{base}_last_reading") == numbers.get(f"{base}_kept_reading")
        weights = {"kept": "kept weights (lowest RMSE on the validation pool)",
                   "last": "last weights" + (" (the same as the kept ones)" if same else "")}[which]
        return f"{what}, {'shared loader' if shared else 'own input code'}, seed {numbers.get(f'{base}_seed')}, {weights}"
    if job == "baseline":
        return BASELINE_VARIANTS.get(stage, stage)
    second = "f_second_start_test_rmse" in numbers
    return {"o": "plain prompt", "d": "optimised prompt", "b": "optimised prompt on a trained adapter",
            "linear_probe": ("probe: frozen encoder, small MLP head (layer norm, dense 512, GELU, dense 30, softmax per "
                             "question); the stage key linear_probe is a name only"), "f20": "20-minute winner",
            "f": "first 2-hour final" + (", first start" + (" (collapsed)" if collapsed else "") if second else ""),
            "f_second_start": "first 2-hour final, second start (same config, same seed)"}.get(stage, stage)


def sizes(job: str, stage: str, info: dict, folder: Path, candidates: dict) -> dict:
    """Size and training columns from the records, with a note on what they cover."""
    numbers, kind, later = info.get("numbers") or {}, info.get("kind"), later_of(stage, info)
    whole = info.get("model_params", numbers.get("encoder_params", numbers.get("f_params", numbers.get("params"))))
    out, note = {"parameters": whole}, []
    if later:
        base, which = later
        out.update(images_seen=numbers.get(f"{base}_kept_images_seen" if which == "kept" else f"{base}_images_seen"),
                   train_seconds=numbers.get(f"{base}_train_seconds"))
        out["parameters"] = numbers.get(f"{base}_params", whole)
        if which == "kept":
            note.append(f"images_seen is up to the kept reading (minute {numbers.get(f'{base}_kept_minute')} of the training clock)")
    elif job == "baseline":
        out["train_seconds"] = numbers.get("train_seconds")
        if stage.endswith("_final"):
            out["images_seen"] = numbers.get("images_seen")
        else:
            note.append(f"images_seen at the selected step ({numbers.get('as_trained_best_step')} of {numbers.get('final_step')}) is not in the records")
    elif stage in ("f", "f_second_start"):
        rec = read_json(folder / ("final_second_start" if stage == "f_second_start" else "final") / "record.json") or {}
        out.update(images_seen=numbers.get(f"{stage}_images_seen"),
                   train_seconds=numbers.get(f"{stage}_train_seconds", rec.get("train_seconds")),
                   trainable_parameters=rec.get("trainable_params"))
        out["parameters"] = rec.get("params_total", rec.get("params", whole)) if kind != MODEL_KIND else whole
    elif stage == "f20":
        c = candidates.get(numbers.get("f20_round")) or {}
        out.update(images_seen=c.get("images_seen"), train_seconds=c.get("train_seconds"), trainable_parameters=c.get("trainable_params"))
        out["parameters"] = c.get("params_total", c.get("params", whole)) if kind != MODEL_KIND else whole
        note.append(f"search run {numbers.get('f20_round')} of {info.get('search_runs')}")
    elif stage == "linear_probe":
        out.update(images_seen=numbers.get("linear_probe_images_seen"), train_seconds=numbers.get("linear_probe_train_seconds"),
                   trainable_parameters=numbers.get("linear_probe_trainable_params"))
    elif stage == "b":
        c = candidates.get(numbers.get("b_text_round")) or {}
        out.update(images_seen=c.get("images_seen"), train_seconds=c.get("train_seconds"))
        note.append(f"the adapter is {numbers.get('b_on')}; images_seen and train_seconds are that run's")
    if info.get("kind") == ENCODER_KIND and out.get("parameters") is not None:
        note.append(ENCODER_PARAMETERS_NOTE)
    out["note"] = "; ".join(note)
    return out


# meaning of the two size columns on the rows of an image encoder
ENCODER_PARAMETERS_NOTE = (
    "parameters: for a head or fine-tuned stage of an image-encoder job, every parameter of the trained model (encoder "
    "+ head, + LoRA where the encoder is trained through it); for the linear probe, the encoder alone as loaded; "
    "trainable_parameters: those updated in training. The encoder-only count is in models.csv, so the trainable count "
    "here can exceed the parameters there without contradiction.")


def gpu_columns(stage: str, info: dict, time: dict | None) -> dict:
    out = {}
    hours = (time or {}).get("vm_hours")
    if hours:
        also, lent = hours.get("also_ran_on_vms_of") or [], hours.get("its_vms_also_ran") or []
        out["job_vm_hours"] = hours["total_hours"]
        out["job_vm_hours_note"] = (hours["what"] + f"; {len(hours['vms'])} VMs"
                                    + (f"; this job also ran on VMs of {', '.join(also)} (their hours are under those jobs)" if also else "")
                                    + (f"; its VMs were later used by {', '.join(lent)} (that time is in this number)" if lent else "")
                                    + "; the later runs ran on other VMs and are not in it")
    else:
        out["job_vm_hours_note"] = "no record of this job's VMs"
    later = later_of(stage, info)
    if not later:
        out["gpu_hours_note"] = NO_STAGE_CLOCK
        return out
    base, which = later
    step = ((time or {}).get("later_runs") or {}).get(base)
    if not step or step.get("training_rc") != 0:
        out["gpu_hours_note"] = "the queue log of the run's VM holds no finished training step for this run"
    elif which == "last":
        out["gpu_hours_note"] = "the same run as the kept weights: its hours are on that row"
    else:
        scored = step.get("scoring_rc") == 0
        seconds = step["training_seconds"] + (step["scoring_seconds"] if scored else 0)
        out["gpu_hours"] = round(seconds / 3600, 3)
        out["gpu_hours_note"] = (
            f"{step['what']}: training step {step['training_seconds']} s"
            + (f", scoring step {step['scoring_seconds']} s" if scored else
               f"; its scoring step did not finish (exit status {step.get('scoring_rc')} after {step.get('scoring_seconds')} s, not counted)"
               if "scoring_rc" in step else "; not scored on test data yet")
            + (f"; {step['training_starts'] - 1} earlier start(s) of the training step were cut off and are not counted" if step.get("training_starts", 1) > 1 else "")
            + f"; not included: {step['not_included']}; counts both the kept and the last weights of the run")
    return out


def stage_rows(labels) -> list[dict]:
    by_stage: dict[tuple, dict] = {}
    for r in read_csv(TABLES / "stages.csv"):
        if r["stage"] in PROGRAM_STAGES:   # these come from program_rows
            continue
        by_stage.setdefault((r["job"], r["stage"]), {})[r["split"]] = r
    all_candidates: dict[str, dict] = {}
    for r in read_csv(TABLES / "candidates.csv"):
        all_candidates.setdefault(r["job"], {})[int(r["round"])] = {
            k: (int(float(r[k])) if k != "train_seconds" else float(r[k])) for k in ("images_seen", "train_seconds", "params") if r.get(k) not in ("", None)}
    rows = []
    for (job, stage), splits in by_stage.items():
        folder = RESULTS / "jobs" / job
        info = read_json(folder / "job.json") or {}
        order = approach_of(job, info.get("kind"), stage)
        if order is None:
            raise AssertionError(f"{job} {stage}: no approach for a job of kind {info.get('kind')!r}")
        for n, c in ((r["round"], r) for r in read_rows(folder / "candidates.jsonl")):   # fields missing in the CSV
            all_candidates.setdefault(job, {}).setdefault(n, {}).update(
                {k: c[k] for k in ("trainable_params", "params_total") if c.get(k) is not None})
        later = later_of(stage, info)
        val = splits.get("val_pool") or splits.get("val")
        subset, full = splits.get("test_subset"), splits.get("test")
        check = subset or val or {}
        rmse, const = as_float(check.get("rmse")), as_float(check.get("rmse_constant"))
        collapsed = None if rmse is None or const is None else bool(abs(rmse - const) <= CONSTANT_WITHIN)
        size = sizes(job, stage, info, folder, all_candidates.get(job, {}))
        sources = [f"results/jobs/{job}/job.json"]
        sources += sorted({s["source"] for s in splits.values() if s["source"] not in sources})
        if (folder / "gpu_time.json").exists():
            sources.append(f"results/jobs/{job}/gpu_time.json")
        recorded = {"test_subset": as_float(subset["rmse"]) if subset else None, "test": as_float(full["rmse"]) if full else None}
        metrics = metric_columns(job, stage, recorded, labels)
        sources += [predictions.shown(job, stage, s) for s in ("test_subset", "test") if f"top_answer_accuracy_{s}" in metrics]
        row = {"approach": APPROACHES[order], "order": order, "job": job, "model": info.get("model", ""), "stage": stage,
               "variant": variant_of(job, stage, info, collapsed),
               "val_rmse": as_float(val["rmse"]) if val else None,
               "validation_set": (VAL_POOL if val["split"] == "val_pool" else VAL_300) if val else "",
               "test_subset_rmse": recorded["test_subset"], "test_rmse": recorded["test"],
               "constant_answer_rmse": as_float(subset["rmse_constant"]) if subset else None,
               "unparsed_values": subset["unparsed_values"] if subset else "",
               "collapsed_to_constant": collapsed,
               "decided_after_test_scores_seen": "yes" if later or job in SEARCH_VARIANTS else "no",
               "note": "; ".join(x for x in (size.pop("note"), (subset or val or {}).get("note")) if x),
               "source": "; ".join(sources)}
        row.update(size)
        row.update(metrics)
        row.update(gpu_columns(stage, info, read_json(folder / "gpu_time.json")))
        rows.append(row)
    return rows


def program_rows(labels) -> list[dict]:
    """Rows of the program searches: variant A's winner (stage ``p``) and variant B's final (stage ``t``) per model.

    A model without scores still gets its rows, and ``note`` gives the reason. The validation RMSE is on the 300
    selection galaxies for ``p`` and on the pool of 2,000 for ``t``. A winner that a reopened search replaced gets a
    marked row if it was scored.
    """
    from . import program_tables

    by_stage: dict[tuple, dict] = {}
    for r in read_csv(TABLES / "stages.csv"):
        if r["stage"] in PROGRAM_STAGES:
            by_stage.setdefault((r["job"], r["stage"]), {})[r["split"]] = r
    winners = {(w["job"], w["variant"]): w for w in program_tables.winners(RESULTS)}
    jobs = sorted(d.name for d in job_folders.dirs(RESULTS)
                  if (read_json(d / "job.json") or {}).get("kind") == MODEL_KIND)
    rows = []
    for job in jobs:
        folder = RESULTS / "jobs" / job
        info = read_json(folder / "job.json") or {}
        steps = {r["step"]: r for r in program_tables.final_rows(folder)}
        stages = [*PROGRAM_ROWS] + [s for s in SUPERSEDED_STAGES if (job, s) in by_stage]
        for stage in stages:
            base = SUPERSEDED_STAGES.get(stage, stage)
            order, superseded = PROGRAM_ROWS[base], stage in SUPERSEDED_STAGES
            variant = "A" if base == "p" else "B"
            w = winners.get((job, variant)) or {}
            splits = by_stage.get((job, stage), {})
            subset, full = splits.get("test_subset"), splits.get("test")
            recorded = {"test_subset": as_float(subset["rmse"]) if subset else None,
                        "test": as_float(full["rmse"]) if full else None}
            notes = [SUPERSEDED_MARK] if superseded else []
            notes += [f"{split}: {why_not_scored(base, split, w, steps, superseded)}" for split in ("test_subset", "test")
                      if recorded[split] is None]
            if w.get("winner_mark") and not superseded:
                notes.append(f"the search's mark of the winner on the 300: {w['winner_mark']}")
            if stage == "t" and w.get("kept_reading_note"):
                notes.append(f"kept reading {w.get('kept_reading')}: {w['kept_reading_note']}")
            starts = (read_json(folder / "records" / f"test_{stage}_full.json") or {}).get("starts") or {}
            starts_at = f"results/jobs/{job}/records/test_{stage}_full.json"
            if not starts and stage == "t":   # variant B keeps this in a separate file
                starts = read_json(folder / "text_search" / "final" / "final_test_starts.json") or {}
                starts_at = f"results/jobs/{job}/text_search/final/final_test_starts.json"
            if starts:
                notes.append(f"full test completed in {'two' if starts.get('n') == 2 else starts.get('n')} starts "
                             f"({starts_at})")
            val, val_set, sources = None, "", [f"results/jobs/{job}/job.json"]
            val_key = "winner_before_reopening_val_rmse" if superseded else "winner_val_rmse"
            if base == "p" and w.get(val_key) not in (None, ""):
                val, val_set = as_float(w[val_key]), VAL_300
                sources.append("results/tables/program_search_winners.csv")
            final_val = steps.get("final: final_val") or {}
            if stage == "t" and final_val.get("state") == "done":
                val, val_set = as_float(final_val.get("rmse")), VAL_POOL
                sources.append(final_val["source"])
            sources += sorted({r["source"] for r in splits.values()} - set(sources))
            const = as_float(subset["rmse_constant"]) if subset else None
            unparsed = subset["unparsed_values"] if subset else ""
            record = read_json(folder / "records" / f"test_{stage}.json") or {}   # test subset
            if subset and const is None and record.get("constant_rmse") is not None:
                const, unparsed = float(record["constant_rmse"]), record.get("unparsed", unparsed)
                sources.append(f"results/jobs/{job}/records/test_{stage}.json")
            collapsed = None if recorded["test_subset"] is None or const is None else \
                bool(abs(recorded["test_subset"] - const) <= CONSTANT_WITHIN)
            metrics = metric_columns(job, stage, recorded, labels)
            sources += [predictions.shown(job, stage, s) for s in ("test_subset", "test") if f"top_answer_accuracy_{s}" in metrics]
            row = {"approach": APPROACHES[order], "order": order, "job": job, "model": info.get("model", ""),
                   "stage": stage, "variant": PROGRAM_VARIANT[stage], "val_rmse": val, "validation_set": val_set,
                   "test_subset_rmse": recorded["test_subset"], "test_rmse": recorded["test"],
                   "constant_answer_rmse": const, "unparsed_values": unparsed,
                   "collapsed_to_constant": collapsed, "decided_after_test_scores_seen": "yes",
                   "gpu_hours_note": NO_STAGE_CLOCK, "note": "; ".join(n for n in notes if n),
                   "source": "; ".join(sources)}
            row.update(metrics)
            rows.append(row)
    return rows


PROGRAM_VARIANT = {"p": "the search's saved winner (variant A)", "t": "the final after the 2-hour run and GEPA (variant B)",
                   "p_superseded": "superseded winner of the search (variant A), before it was reopened",
                   "t_superseded": "superseded final (variant B), before the search was reopened"}


def is_superseded(row: dict) -> bool:
    return row["stage"] in SUPERSEDED_STAGES


def why_not_scored(stage: str, split: str, winner: dict, steps: dict, superseded: bool = False) -> str:
    """Why a test column of a program row is empty."""
    if superseded:
        return "not scored: the search was reopened before this pass was stored"
    if not winner:
        return "not scored yet: the search has not ended"
    if stage == "p":
        return "not scored yet: the winner's pass on this split is not exported yet"
    step = steps.get(f"final: final_{split}")
    if step is None:
        before = ("" if any(k.startswith("GEPA") for k in steps) else
                  " (GEPA not done)" if any(k.startswith("2-hour run") for k in steps) else " (2-hour run not done)")
        return f"not scored yet: the final has not started{before}"
    if step["state"] == "done":
        return "not scored yet: the pass is done but not exported yet"
    reason = f"; {step['note']}" if step.get("note") else ""
    return f"not scored yet: the final's pass is {step['state']}{reason}"


def posttraining_rows() -> list[dict]:
    """Approach 11, copied from ``posttraining.csv``."""
    rows = []
    for r in read_csv(TABLES / "posttraining.csv"):
        get = lambda *names: next((r[n] for n in names if r.get(n) not in ("", None)), "")
        what = [f"{k}: {r[k]}" for k in ("members", "state", "reason", "note") if r.get(k) not in ("", None)]
        rows.append({"approach": APPROACHES[POSTTRAINING], "order": POSTTRAINING, "job": get("job"), "model": get("model"), "stage": get("stage"),
                     "variant": ": ".join(x for x in (get("step"), get("variant")) if x),
                     "val_rmse": as_float(get("val_rmse_after")), "validation_set": get("validation_set"),
                     "test_subset_rmse": as_float(get("test_subset_rmse_after")), "test_rmse": as_float(get("test_rmse_after")),
                     "gpu_hours": as_float(get("gpu_hours")),
                     "gpu_hours_note": get("gpu_hours_note") or ("as given in results/tables/posttraining.csv" if get("gpu_hours") else
                                                                 "none given in results/tables/posttraining.csv"),
                     "decided_after_test_scores_seen": "yes",
                     "top_answer_note": "not computed for post-training variants: their numbers are taken from results/tables/posttraining.csv only",
                     "note": "; ".join(([SUPERSEDED_MARK] if get("stage") in SUPERSEDED_STAGES else []) + what + [f"before the step: validation {get('val_rmse_before') or 'none'}, test subset "
                                               f"{get('test_subset_rmse_before') or 'none'}, full test {get('test_rmse_before') or 'none'}"]),
                     "source": "; ".join(x for x in ("results/tables/posttraining.csv", get("source")) if x)})
    return rows


def key(row: dict) -> tuple:
    return row["order"], row["job"], row["stage"], row["variant"]


def build(labels=None) -> list[dict]:
    """The rows of approaches.csv. Without labels the top-answer columns stay empty."""
    rows = stage_rows(labels) + program_rows(labels) + posttraining_rows()
    position = lambda r: (STAGE_ORDER.index(r["stage"]) if r["stage"] in STAGE_ORDER else len(STAGE_ORDER), r["stage"])
    rows.sort(key=lambda r: (r["order"], r["job"], position(r), r["variant"]))
    seen = set()
    for r in rows:
        if key(r) in seen:
            raise AssertionError(f"two rows for {key(r)}")
        seen.add(key(r))
    return rows


def summary(rows: list[dict]) -> list[dict]:
    out = []
    for order, name in APPROACHES.items():
        mine = [r for r in rows if r["order"] == order]
        ranked = [r for r in mine if not is_superseded(r)]   # superseded winners do not compete for the best row
        subset = sorted((r for r in ranked if r.get("test_subset_rmse") is not None), key=lambda r: r["test_subset_rmse"])
        full = sorted((r for r in ranked if r.get("test_rmse") is not None), key=lambda r: r["test_rmse"])
        timed = [r for r in mine if r.get("gpu_hours") is not None]
        label = lambda r: " / ".join(x for x in (r["job"], r["variant"]) if x)
        note = ""
        if order == POSTTRAINING and not mine:
            note = "results/tables/posttraining.csv is not there: no rows yet"
        out.append({
            "approach": name, "order": order, "rows": len(mine), "rows_with_test_subset_rmse": len(subset),
            "best_test_subset_rmse": subset[0]["test_subset_rmse"] if subset else None,
            "best_test_subset_row": label(subset[0]) if subset else "",
            "median_test_subset_rmse": statistics.median(r["test_subset_rmse"] for r in subset) if subset else None,
            "worst_test_subset_rmse": subset[-1]["test_subset_rmse"] if subset else None,
            "rows_with_test_rmse": len(full), "best_test_rmse": full[0]["test_rmse"] if full else None,
            "best_test_row": label(full[0]) if full else "",
            "gpu_hours_known_total": round(sum(r["gpu_hours"] for r in timed), 3) if timed else None,
            "rows_with_gpu_hours": len(timed), "rows_without_gpu_hours": len(mine) - len(timed),
            "gpu_hours_note": ("the sum of gpu_hours over the rows that have one: the stage's own wall clock on its VM. The other rows "
                               "have no stage clock in the records; a later run's hours are on the row of its kept weights only"
                               if mine else ""),
            "collapsed_to_constant_rows": sum(1 for r in mine if r.get("collapsed_to_constant") is True),
            "collapsed_rule": COLLAPSED_RULE if mine else "",
            "note": "; ".join(x for x in (note, f"{len(mine) - len(ranked)} superseded row(s) counted in rows, not in the "
                                                  "test columns of this summary" if len(mine) > len(ranked) else "") if x)})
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

    labels = test_labels()
    if labels is None:
        print("GZ2_DIR is not set (the test labels are needed): approaches.csv and approach_summary.csv not rebuilt, existing files left")
        return 0
    if labels[0] != predictions.ids("test"):
        raise AssertionError("the ids of results/predictions/ids/test.npz are not the test split's ids in the labels' order")
    rows = build(labels)
    write_csv("approaches.csv", COLUMNS, rows)
    write_csv("approach_summary.csv", SUMMARY_COLUMNS, summary(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
