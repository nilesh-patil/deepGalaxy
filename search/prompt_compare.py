"""The prompt and program rows on the full test split and their paired comparisons, from stored predictions
(``results/protocol_dspy_autoresearch.md``).

    python -m search.prompt_compare

``results/tables/prompt_rows_full_test.csv``: RMSE, unparsed values, constant-answer RMSE and seconds per galaxy for
each model and row in ``ROWS``. The full-test pass is also compared with the test-subset pass, since replies can depend
on how requests are batched.

``results/tables/program_search_comparisons.csv``: first minus second with the paired bootstrap interval of
``search/analysis.py``, better if below zero, worse if above, otherwise not told apart, then the count over the nine
models. No correction for multiple comparisons.
"""

from __future__ import annotations

import csv
import json
import math

import numpy as np

from . import analysis, predictions, program_tables
from . import posttraining as pt

TABLES = analysis.TABLES
JOBS = ("gemma4-e2b", "lfm25-vl-16b", "lfm25-vl-450m", "qwen35-08b", "qwen35-2b", "qwen35-4b", "qwen35-9b",
        "smolvlm-256m", "smolvlm2-22b")
ROWS = {"o": "plain prompt", "d": "DSPy prompt", "p": "DSPy program found by the search",
        "b": "DSPy prompt on a trained adapter", "t": "text route trained, config and program searched together"}
# rows that cannot exist, any other without a prediction is "not scored yet"
NOT_RUN = {("qwen35-9b", "b"): "no adapter: this model has no stage b (no text-route run of it finished), and none is trained for this"}
COLLAPSED = 0.002
WITHIN = 0.002
SEEN = "yes"
MEAN = "predicting the mean"
# (first, second, role, split the role applies to), computed on both test splits where predictions exist
COMPARISONS = (("d", "o", "secondary", None), ("d", MEAN, "secondary", None),
               ("p", "d", "primary", "test_subset"), ("p", MEAN, "secondary", None), ("p", "b", "secondary", None),
               ("t", "f", "primary", "test"), ("t", "b", "secondary", None), ("t", "p", "secondary", None),
               ("t", MEAN, "secondary", None))
FULL_COLUMNS = ["job", "model", "row", "what", "state", "reason", "test_subset_rmse", "test_rmse", "test_n",
                "test_pass_rmse_on_the_subset", "subset_galaxies_identical_in_both_passes", "unparsed_values",
                "rmse_constant", "collapsed_to_a_constant", "mark_from_the_search", "seconds_per_galaxy", "scoring_hours",
                "decided_after_test_scores_seen", "source"]
PAIR_COLUMNS = ["job", "comparison", "first", "second", "role", "split", "n", "rmse_first", "rmse_second", "delta",
                "low", "high", "share_below_zero", "verdict", "label", "state", "reason", "better", "worse",
                "not_told_apart", "not_computed", "n_resamples", "decided_after_test_scores_seen", "source"]


def mean_prediction() -> tuple[np.ndarray, int]:
    """Mean of each answer over the counted training cells without the validation pool, and the number of galaxies."""
    from vlm import data

    df = data.load_labels("train")
    df = df[~df["id_str"].isin(set(data.read_val_ids()))]
    targets = df[data.FRACTION_COLUMNS].to_numpy(dtype=np.float64)
    asked = pt.counted(targets, df[data.VOTES_COLUMNS].to_numpy())
    return np.array([targets[asked[:, k], k].mean() for k in range(targets.shape[1])]), len(df)


def head_final(job: str, recorded: dict) -> str:
    """The regression-head final of a model: ``f`` or ``f_second_start``, whichever has the lower recorded validation
    RMSE (``results/protocol_posttraining.md``)."""
    both = [s for s in ("f", "f_second_start") if (job, s) in recorded]
    return min(both, key=lambda s: (recorded[(job, s)], s)) if both else "f"


def constant_rmse(pred: np.ndarray, split: str) -> float:
    """RMSE with each answer replaced by its mean over the galaxies."""
    filled = pt.filled(pred)
    return pt.rmse(np.tile(filled.mean(axis=0), (len(filled), 1)), split)


SUPERSEDED = "p_superseded"


def verdict(low: float, high: float) -> str:
    return "better" if high < 0 else "worse" if low > 0 else "not told apart"


def full_rows(info: dict) -> list[dict]:
    place = {g: i for i, g in enumerate(predictions.ids("test"))}
    subset_rows = np.array([place[g] for g in predictions.ids("test_subset")])
    out = []
    # the mark of the search's winner on the 300 (constant answer, same as the given program), also for unscored rows
    marks = {(w["job"], {"A": "p", "B": "t"}[w["variant"]]): w["winner_mark"] for w in program_tables.winners(analysis.RESULTS)}
    for job in JOBS:
        for row, what in ROWS.items():
            r = {"job": job, "model": info[job].get("model", ""), "row": row, "what": what,
                 "mark_from_the_search": marks.get((job, row)) or None, "decided_after_test_scores_seen": SEEN}
            sub = predictions.load(job, row, "test_subset") if predictions.have(job, row, "test_subset") else None
            if sub is not None:
                r["test_subset_rmse"] = pt.rmse(sub, "test_subset")
            if not predictions.have(job, row, "test"):
                reason = NOT_RUN.get((job, row))
                out.append(r | {"state": "not run" if reason else "not scored yet", "reason": reason or ""})
                continue
            full = predictions.load(job, row, "test")
            score, constant = pt.rmse(full, "test"), constant_rmse(full, "test")
            r.update({"state": "scored", "test_rmse": score, "test_n": len(full),
                      "test_pass_rmse_on_the_subset": pt.rmse(full[subset_rows], "test_subset"),
                      "unparsed_values": int((~np.isfinite(full)).sum()), "rmse_constant": constant,
                      "collapsed_to_a_constant": "yes" if abs(score - constant) <= COLLAPSED else "no",
                      "source": predictions.shown(job, row, "test")})
            if sub is not None:
                r["subset_galaxies_identical_in_both_passes"] = int(sum(
                    np.array_equal(a, b, equal_nan=True) for a, b in zip(full[subset_rows], sub)))
            record = analysis.RESULTS / "jobs" / job / "records" / f"test_{row}_full.json"
            if record.exists():
                rec = json.loads(record.read_text())
                if "predict" in rec:   # written by vlm.evaluate
                    seconds, load, n = rec["predict"]["seconds"], rec.get("load_seconds", 0.0), rec["n"]
                else:                  # written by search.program_run
                    took = rec["seconds"]   # for a split pass, the sum over its parts
                    seconds, load, n = took.get("score_summed_over_parts", took["score"]), 0.0, len(full)
                r["seconds_per_galaxy"] = round(seconds / n, 4)
                r["scoring_hours"] = round((seconds + load) / 3600, 3)
            out.append(r)
        # the winner before the search was reopened, scored on the test subset only
        if predictions.have(job, SUPERSEDED, "test_subset"):
            out.append({"job": job, "model": info[job].get("model", ""), "row": SUPERSEDED,
                        "what": "DSPy program that had won before the search was reopened",
                        "decided_after_test_scores_seen": SEEN, "state": "superseded",
                        "reason": "superseded by the reopened search; its full-test pass was stopped before halfway",
                        "test_subset_rmse": pt.rmse(predictions.load(job, SUPERSEDED, "test_subset"), "test_subset")})
    return out


def pair_rows(recorded: dict) -> list[dict]:
    mean, _ = mean_prediction()
    pairs, out = pt.Pairs(), []
    for first, second, role, role_split in COMPARISONS:
        name = f"{ROWS[first]} minus {ROWS.get(second, 'the regression-head final' if second == 'f' else second)}"
        for split in pt.TEST_SPLITS:
            rows = []
            for job in JOBS:
                b = head_final(job, recorded) if second == "f" else second
                r = {"job": job, "comparison": name, "first": first, "second": b, "split": split,
                     "role": role if role_split in (None, split) else "secondary", "n_resamples": analysis.N_RESAMPLES,
                     "decided_after_test_scores_seen": SEEN}
                missing = [s for s in (first, b) if s != MEAN and not predictions.have(job, s, split)]
                if missing:
                    why = "; ".join(NOT_RUN.get((job, s)) or f"row {s} has no prediction on this split yet" for s in missing)
                    rows.append(r | {"state": "not computed", "reason": why})
                    continue
                pa = predictions.load(job, first, split)
                pb = np.tile(mean, (len(pa), 1)) if b == MEAN else predictions.load(job, b, split)
                r.update({"state": "computed", "n": len(pa), "source": "; ".join(
                    predictions.shown(job, s, split) for s in (first, b) if s != MEAN)})
                pairs.add(split, r, pa, pb)
                rows.append(r)
            out.append(rows)
    pairs.finish()
    flat = []
    for rows in out:
        for r in rows:
            p = "test_subset" if r["split"] == "test_subset" else "test"
            if r["state"] == "computed":
                r.update({"rmse_first": r.pop(f"{p}_rmse_after"), "rmse_second": r.pop(f"{p}_rmse_before"),
                          "delta": r.pop(f"{p}_delta"), "low": r.pop(f"{p}_low"), "high": r.pop(f"{p}_high"),
                          "share_below_zero": r.pop(f"{p}_share_below_zero")})
                r["verdict"] = verdict(r["low"], r["high"])
                if r["first"] == "t" and r["second"].startswith("f") and r["split"] == "test":
                    r["label"] = f"within {WITHIN} of the head" if r["high"] < WITHIN else f"not within {WITHIN} of the head"
            flat.append(r)
        count = lambda v: sum(1 for r in rows if r.get("verdict") == v)   # noqa: E731
        flat.append({"job": "all nine", "comparison": rows[0]["comparison"], "first": rows[0]["first"],
                     "second": "f" if rows[0]["second"].startswith("f") and rows[0]["first"] == "t" else rows[0]["second"],
                     "role": rows[0]["role"], "split": rows[0]["split"], "state": "count of verdicts",
                     "better": count("better"), "worse": count("worse"), "not_told_apart": count("not told apart"),
                     "not_computed": sum(1 for r in rows if r["state"] == "not computed"),
                     "n_resamples": analysis.N_RESAMPLES, "decided_after_test_scores_seen": SEEN})
    return flat


def write(path, columns: list[str], rows: list[dict]) -> None:
    def cell(v):
        if isinstance(v, float):
            return "" if math.isnan(v) else repr(v)
        return "" if v is None else v

    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: cell(r.get(c)) for c in columns})


def main():
    info = {job: json.loads((analysis.RESULTS / "jobs" / job / "job.json").read_text()) for job in JOBS}
    TABLES.mkdir(parents=True, exist_ok=True)
    full = full_rows(info)
    write(TABLES / "prompt_rows_full_test.csv", FULL_COLUMNS, full)
    pairs = pair_rows(pt.recorded("val"))
    write(TABLES / "program_search_comparisons.csv", PAIR_COLUMNS, pairs)
    print(f"{sum(r['state'] == 'scored' for r in full)} of {len(full)} rows scored on the full test split; "
          f"{sum(r['state'] == 'computed' for r in pairs)} comparisons computed")


if __name__ == "__main__":
    main()
