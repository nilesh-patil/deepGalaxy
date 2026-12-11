"""Post-training steps on finished runs: ensembles, question-tree consistency, recalibration and the table rows of
test-time augmentation, by the rules of ``results/protocol_posttraining.md``.

    python -m search.posttraining          (pixi run posttraining)

Reads ``results/predictions``, ``results/tables/stages.csv`` and the Galaxy Zoo 2 labels (``GZ2_DIR``). ``choose()``
picks ensembles and fits lines on validation data (``posttraining_choices.csv``), then ``score()`` opens the test
predictions (``posttraining.csv``). All of it was decided after test scores had been seen.
"""

from __future__ import annotations

import csv
import math
import os

import numpy as np

from . import analysis, predictions

TABLES = analysis.TABLES

FIRST_FINAL_STAGES = ("f", "f_second_start")
BASELINE = "baseline"
FAMILIES = {
    "fine-tuned vision-language model + head": ("gemma4-e2b", "lfm25-vl-16b", "lfm25-vl-450m", "qwen35-08b", "qwen35-2b",
                                                "qwen35-4b", "qwen35-9b", "smolvlm-256m", "smolvlm2-22b"),
    "image encoder + head": ("enc-dinov3", "enc-siglip2"),
    "CNN search": ("cnn-search",),
    "transformer search": ("tf-search",),
}
# job -> stage names of its later runs (results/protocol_phase3.md, results/tables/later_runs.csv)
LATER = {
    "cnn-search": ("f_bestval", "shared_f_bestval", "shared_f_bestval_seed1", "shared_f_moredata_desi",
                   "shared_f_moredata_all", "shared_f_moredata_all_seed1"),
    "tf-search": ("f_bestval", "shared_f_bestval", "shared_f_bestval_seed1", "shared_f_moredata_desi",
                  "shared_f_moredata_all", "shared_f_moredata_all_seed1"),
    "enc-dinov3": ("f_bestval",),
}
TEST_SPLITS = ("test_subset", "test")
SEEN = "yes"
FLATTERED_300 = ("the 300 validation galaxies were also the selection set of the searches that produced the first "
                 "finals, so what is chosen or fitted on them is flattered")
FLATTERED_POOL = ("the kept weights of the later runs were chosen on the validation pool, so what is chosen or fitted "
                  "on it is flattered for them")

# test-time augmentation: (job, stage of the stored predictions, will it run, reason if not, note in the table)
TTA = [
    ("tf-search", "shared_f_bestval_kept", True, "",
     "its predict function already averages 8 views of its log-polar image (8 angle shifts and mirrors, not "
     "quarter-turns); this step adds the 8 flips and quarter-turns of the image on top"),
    ("enc-dinov3", "f_bestval_kept", True, "", ""),
    ("cnn-search", "shared_f_bestval_kept", False,
     "not run: its predict function already averages the 8 flips and quarter-turns of its evaluation view, so "
     "this step would return the stored predictions", ""),
    ("cnn-search", "f_bestval_kept", False,
     "not run: its predict function already averages the 8 flips and quarter-turns of its evaluation view, so "
     "this step would return the stored predictions", ""),
    ("enc-siglip2", "f", False, "not run: weights not kept", ""),
    ("smolvlm-256m", "f", False, "not run: weights not kept", ""),
    ("lfm25-vl-16b", "f", False, "not run: weights not kept", ""),
]
TTA_SUFFIX = "_tta"   # <stage>_tta holds the augmented predictions of <stage>

CHOICE_COLUMNS = ["kind", "name", "job", "stage", "validation_set", "answer", "a", "b", "cells", "val_rmse",
                  "val300_rmse", "recorded_val_rmse", "chosen", "note"]
COLUMNS = ["step", "variant", "job", "stage", "what_was_done", "members", "reference", "validation_set",
           "val_rmse_before", "val_rmse_after",
           "test_subset_rmse_before", "test_subset_rmse_after", "test_subset_delta", "test_subset_low",
           "test_subset_high", "test_subset_share_below_zero",
           "test_rmse_before", "test_rmse_after", "test_delta", "test_low", "test_high", "test_share_below_zero",
           "n_resamples", "state", "reason", "gpu_hours", "decided_after_test_scores_seen", "note", "source",
           "test_subset_share_abs_delta_below_1e-12", "test_share_abs_delta_below_1e-12"]
ROUNDING = 1e-12   # below this a resampled difference is rounding error


# the operations

def filled(pred: np.ndarray) -> np.ndarray:
    """The prediction as the scorer sees it: 1/k for values that are not finite, then clipped to [0, 1]."""
    from vlm.score import _uniform_fallback

    pred = np.asarray(pred, dtype=np.float64)
    return np.clip(np.where(np.isfinite(pred), pred, _uniform_fallback()[None, :]), 0.0, 1.0)


def project_block(x: np.ndarray) -> np.ndarray:
    """Euclidean projection of each row of ``x`` (N, k) onto the simplex {v >= 0, sum v = 1}, by sorting."""
    x = np.asarray(x, dtype=np.float64)
    n, k = x.shape
    u = -np.sort(-x, axis=1)
    css = np.cumsum(u, axis=1) - 1.0
    steps = np.arange(1, k + 1)
    rho = (u - css / steps > 0).sum(axis=1)            # at least 1, since u[0] - (u[0] - 1) > 0
    theta = css[np.arange(n), rho - 1] / rho
    return np.maximum(x - theta[:, None], 0.0)


def project(pred: np.ndarray) -> np.ndarray:
    from vlm.data import QUESTION_SLICES

    out = np.empty(pred.shape, dtype=np.float64)
    for sl in QUESTION_SLICES.values():
        out[:, sl] = project_block(pred[:, sl])
    return out


def counted(targets: np.ndarray, votes: np.ndarray) -> np.ndarray:
    """The cells the scorer counts: at least one vote on the question and a finite target."""
    from vlm.data import QUESTION_SLICES

    asked = np.zeros(targets.shape, dtype=bool)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        asked[:, sl] = (votes[:, j] >= 1)[:, None]
    return asked & np.isfinite(targets)


def fit_lines(pred: np.ndarray, targets: np.ndarray, votes: np.ndarray) -> list[tuple[float, float, int]]:
    """Least-squares line target = a * prediction + b per answer, over the counted cells, as (a, b, cells). The identity
    (1, 0) when there are fewer than 3 cells or all predictions are equal."""
    mask = counted(targets, votes)
    lines = []
    for k in range(pred.shape[1]):
        m = mask[:, k]
        p, y = pred[m, k], targets[m, k].astype(np.float64)
        if len(p) < 3 or np.ptp(p) == 0.0:
            lines.append((1.0, 0.0, int(len(p))))
            continue
        pm, ym = p.mean(), y.mean()
        a = float(((p - pm) * (y - ym)).sum() / ((p - pm) ** 2).sum())
        lines.append((a, float(ym - a * pm), int(len(p))))
    return lines


def apply_lines(pred: np.ndarray, lines) -> np.ndarray:
    a = np.array([l[0] for l in lines])
    b = np.array([l[1] for l in lines])
    return np.clip(pred * a[None, :] + b[None, :], 0.0, 1.0)


# labels, predictions, scores

_LABELS: dict = {}


def labels(split: str):
    """(targets, votes) in the row order of the stored predictions."""
    if split not in _LABELS:
        from vlm import data

        df = data.load_labels("test" if split.startswith("test") else "train")
        row = {s: i for i, s in enumerate(df["id_str"].tolist())}
        rows = np.array([row[s] for s in predictions.ids(split)])
        _LABELS[split] = (df[data.FRACTION_COLUMNS].to_numpy()[rows].astype(np.float32),
                          df[data.VOTES_COLUMNS].to_numpy()[rows].astype(np.int32))
    return _LABELS[split]


def _val(job: str, stage: str, split: str) -> np.ndarray:
    """A filled validation prediction. Whatever chooses or fits loads through here, so test splits are refused."""
    if split not in ("val", "val_pool"):
        raise AssertionError(f"{split} is not validation data")
    return filled(predictions.load(job, stage, split))


def rmse(pred: np.ndarray, split: str) -> float:
    from vlm.score import score

    targets, votes = labels(split)
    return score(pred, targets, votes)["rmse"]


def first_300(pred_pool: np.ndarray) -> np.ndarray:
    place = {s: i for i, s in enumerate(predictions.ids("val_pool"))}
    return pred_pool[np.array([place[s] for s in predictions.ids("val")])]


def entries() -> dict[tuple[str, str], set[str]]:
    out: dict[tuple[str, str], set[str]] = {}
    for r in predictions.manifest():
        if r["job"] and r["split"] in predictions.SPLITS:
            out.setdefault((r["job"], r["stage"]), set()).add(r["split"])
    return out


def validation_split(have: set[str]) -> str | None:
    return "val_pool" if "val_pool" in have else ("val" if "val" in have else None)


def recorded(split: str) -> dict[tuple[str, str], float]:
    """(job, stage) -> RMSE recorded for the split in stages.csv."""
    out = {}
    with open(TABLES / "stages.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == split and r["rmse"] != "":
                out[(r["job"], r["stage"])] = float(r["rmse"])
    return out


def is_tta(stage: str) -> bool:
    return stage.endswith(TTA_SUFFIX)


# ensemble members

def ranked(items: dict) -> list:
    return sorted(items, key=lambda k: (items[k], k[0], k[1]))


def ensembles(have: dict) -> dict[str, dict]:
    """The six ensembles of the protocol, chosen by recorded validation RMSE. ``waiting`` says what is missing."""
    val, pool = recorded("val"), recorded("val_pool")
    cand: dict[tuple[str, str], float] = {}
    for job in sorted({j for fam in FAMILIES.values() for j in fam}):
        own = {(job, s): val[(job, s)] for s in FIRST_FINAL_STAGES if (job, s) in val}
        if own:
            best = ranked(own)[0]
            cand[best] = own[best]
    bar = min((v for (j, _), v in val.items() if j == BASELINE), default=None)
    out: dict[str, dict] = {}
    order = ranked(cand)
    out["E1"] = {"rule": "the three first finals with the lowest validation RMSE on the 300", "set": "val",
                 "members": order[:3]}
    ahead = [m for m in order if bar is not None and cand[m] < bar]
    out["E2"] = {"rule": "every first final whose validation RMSE on the 300 is below the lowest of the retrained "
                         "2018 network's variants", "set": "val", "members": ahead}
    per_family = []
    for family, jobs in FAMILIES.items():
        inside = [m for m in ahead if m[0] in jobs]
        if inside:
            per_family.append(inside[0])
    out["E3"] = {"rule": "from every family with a member in E2, its first final with the lowest validation RMSE on "
                         "the 300", "set": "val", "members": sorted(per_family, key=lambda m: (cand[m], m))}
    for name, job in (("E4", "cnn-search"), ("E5", "tf-search")):
        out[name] = {"rule": f"the kept weights of the shared-loader control runs of {job}, both seeds", "set": "val_pool",
                     "members": [(job, "shared_f_bestval_kept"), (job, "shared_f_bestval_seed1_kept")]}
    waiting = [f"{job}/{run}" for job, runs in LATER.items() for run in runs if (job, run + "_kept") not in pool]
    best_later = []
    for job, runs in LATER.items():
        own = {(job, run + "_kept"): pool[(job, run + "_kept")] for run in runs if (job, run + "_kept") in pool}
        if own:
            best_later.append(ranked(own)[0])
    out["E6"] = {"rule": "for each of cnn-search, tf-search and enc-dinov3 the later run whose kept weights have the "
                         "lowest RMSE on the validation pool", "set": "val_pool", "members": best_later,
                 "waiting": ("not every later run has a validation-pool score yet: " + ", ".join(waiting)) if waiting else ""}
    for name, e in out.items():
        e.setdefault("waiting", "")
        e["recorded"] = {m: (val if e["set"] == "val" else pool).get(m) for m in e["members"]}
        lacking = [f"{j}/{s}.{e['set']}" for j, s in e["members"] if e["set"] not in have.get((j, s), set())]
        if lacking and not e["waiting"]:
            e["waiting"] = "no validation prediction file for: " + ", ".join(lacking)
        if not e["members"]:
            e["waiting"] = e["waiting"] or "no member meets the rule"
    return out


# choosing and fitting, on validation data

def choose() -> dict:
    have = entries()
    ens = ensembles(have)
    rows = []
    for name, e in ens.items():
        e["val_rmse"] = e["val300_rmse"] = None
        e["member_val"] = {}
        if not e["waiting"]:
            arrays = [_val(j, s, e["set"]) for j, s in e["members"]]
            for m, a in zip(e["members"], arrays):
                e["member_val"][m] = rmse(a, e["set"])
            mean = np.mean(arrays, axis=0)
            e["val_rmse"] = rmse(mean, e["set"])
            e["val300_rmse"] = e["val_rmse"] if e["set"] == "val" else rmse(first_300(mean), "val")
            e["best_member"] = ranked(e["member_val"])[0]
    ready = all(not e["waiting"] for e in ens.values())
    chosen = min(ens, key=lambda n: (ens[n]["val300_rmse"], n)) if ready else None
    for name, e in ens.items():
        note = FLATTERED_300 if e["set"] == "val" else FLATTERED_POOL
        for m in e["members"]:
            rows.append({"kind": "ensemble member", "name": name, "job": m[0], "stage": m[1], "validation_set": e["set"],
                         "val_rmse": e["member_val"].get(m), "recorded_val_rmse": e["recorded"].get(m),
                         "note": "best single member" if e.get("best_member") == m else ""})
        rows.append({"kind": "ensemble", "name": name, "validation_set": e["set"], "val_rmse": e["val_rmse"],
                     "val300_rmse": e["val300_rmse"], "chosen": ("yes" if name == chosen else "no") if ready else "",
                     "note": "; ".join(x for x in (e["rule"], e["waiting"], note) if x)})
    rows.append({"kind": "combined pipeline", "name": chosen or "", "chosen": "yes" if chosen else "",
                 "note": "the ensemble with the lowest RMSE on the 300 validation galaxies, then the projection"
                         if chosen else "not chosen yet: " + "; ".join(f"{n}: {e['waiting']}" for n, e in ens.items() if e["waiting"])})
    lines = {}
    from vlm.data import ANSWER_KEYS

    for (job, stage), splits in sorted(have.items()):
        vs = validation_split(splits)
        if vs is None or is_tta(stage) or not (splits & set(TEST_SPLITS)):
            continue
        targets, votes = labels(vs)
        lines[(job, stage)] = fit_lines(_val(job, stage, vs), targets, votes)
        for (q, ans), (a, b, cells) in zip(ANSWER_KEYS, lines[(job, stage)]):
            rows.append({"kind": "recalibration line", "name": "linear map per answer", "job": job, "stage": stage,
                         "validation_set": vs, "answer": f"{q}: {ans}", "a": a, "b": b, "cells": cells})
    analysis.write_csv("posttraining_choices.csv", CHOICE_COLUMNS, rows)
    return {"have": have, "ensembles": ens, "chosen": chosen, "lines": lines}


# scores on the test splits

class Pairs:
    """(after, before) prediction pairs per test split. All pairs of a split share the resamples of
    ``analysis.resampled_rmse`` (seed 0), so each result equals ``analysis.paired_bootstrap`` on that pair."""

    def __init__(self):
        self.items: dict[str, list] = {s: [] for s in TEST_SPLITS}

    def add(self, split: str, row: dict, after: np.ndarray, before: np.ndarray):
        targets, votes = labels(split)
        sa, cells = analysis.per_galaxy(after, targets, votes)
        sb, _ = analysis.per_galaxy(before, targets, votes)
        self.items[split].append((row, sa, sb, cells))

    def finish(self):
        for split, items in self.items.items():
            if not items:
                continue
            cells = items[0][3]
            boot = analysis.resampled_rmse(np.stack([x for _, sa, sb, _ in items for x in (sa, sb)]), cells)
            p = "test_subset" if split == "test_subset" else "test"
            for i, (row, sa, sb, _) in enumerate(items):
                after, before = math.sqrt(sa.sum() / cells.sum()), math.sqrt(sb.sum() / cells.sum())
                s = analysis.summarise(after - before, boot[2 * i] - boot[2 * i + 1])
                row.update({f"{p}_rmse_before": before, f"{p}_rmse_after": after, f"{p}_delta": s["delta"],
                            f"{p}_low": s["low"], f"{p}_high": s["high"], f"{p}_share_below_zero": s["share_below_zero"]})
                at_rounding = float(np.mean(np.abs(boot[2 * i] - boot[2 * i + 1]) < ROUNDING))
                row[f"{p}_share_abs_delta_below_1e-12"] = at_rounding
                if at_rounding > 0:
                    said = (f"{p}: {at_rounding:g} of the resampled differences are smaller than 1e-12 in size, i.e. "
                            f"at rounding size; {p}_share_below_zero counts their signs there and is not evidence of "
                            "a direction")
                    if row["step"] == "consistency":
                        changed = int(np.sum(np.abs(sa - sb) > ROUNDING))
                        largest = float(np.max(np.abs(sa - sb)))
                        said += (f"; the projection changes a galaxy's errors by at most rounding where its answers "
                                 f"already sum to one: {changed} of {sa.size} galaxies have squared-error sums that "
                                 f"differ by more than 1e-12, the largest difference between the two sets' "
                                 f"squared-error sums being {largest:.2g}, and a resample that draws none of them "
                                 "gives a difference at rounding size")
                    row["note"] = f"{row['note']}; {said}" if row.get("note") else said


def base(step: str, variant: str, job: str, stage: str, **more) -> dict:
    return dict({"step": step, "variant": variant, "job": job, "stage": stage, "state": "computed", "gpu_hours": 0.0,
                 "n_resamples": analysis.N_RESAMPLES, "decided_after_test_scores_seen": SEEN}, **more)


def flattery(split: str | None) -> str:
    return {"val": FLATTERED_300, "val_pool": FLATTERED_POOL}.get(split, "")


def files(pairs) -> str:
    return "; ".join(f"results/predictions/{predictions.name(j, s, sp)}" for j, s, sp in pairs)


def score(chosen: dict) -> list[dict]:
    have, ens, lines = chosen["have"], chosen["ensembles"], chosen["lines"]
    rows, pairs = [], Pairs()

    def load(job, stage, split):
        return filled(predictions.load(job, stage, split))

    # ensembles
    for name, e in ens.items():
        members = "; ".join(f"{j}/{s}" for j, s in e["members"])
        row = base("ensemble", name, "ensemble", name, what_was_done="plain mean of the members' stored predictions; " + e["rule"],
                   members=members, validation_set=e["set"], note=flattery(e["set"]))
        rows.append(row)
        if e["waiting"]:
            row.update(state="not computed", reason=e["waiting"], n_resamples=None)
            continue
        best = e["best_member"]
        row.update(reference=f"best single member by validation: {best[0]}/{best[1]}", val_rmse_before=e["member_val"][best],
                   val_rmse_after=e["val_rmse"], source=files([(j, s, e["set"]) for j, s in e["members"]]))
        lacking = []
        for split in TEST_SPLITS:
            gone = [f"{j}/{s}.{split}" for j, s in e["members"] if split not in have.get((j, s), set())]
            if gone:
                lacking += gone
                continue
            pairs.add(split, row, np.mean([load(j, s, split) for j, s in e["members"]], axis=0), load(*best, split))
        if lacking:
            row.update(reason="no prediction file for: " + ", ".join(lacking),
                       state="computed where the files exist" if len(lacking) < len(TEST_SPLITS) * len(e["members"]) else "not computed")

    # question-tree consistency, for all stored predictions
    for (job, stage), splits in sorted(have.items()):
        if is_tta(stage):
            continue
        vs = validation_split(splits)
        row = base("consistency", "projection onto the simplex per question", job, stage,
                   what_was_done="each question's block of values moved to the nearest point with non-negative values that sum to 1",
                   reference="the same run, unmodified", validation_set=vs or "",
                   source=files([(job, stage, sp) for sp in predictions.SPLITS if sp in splits]))
        if vs:
            v = _val(job, stage, vs)
            row.update(val_rmse_before=rmse(v, vs), val_rmse_after=rmse(project(v), vs),
                       note="validation scores shown for information; they play no part in this step")
        tests = [sp for sp in TEST_SPLITS if sp in splits]
        for split in tests:
            p = load(job, stage, split)
            pairs.add(split, row, project(p), p)
        if not tests:
            row.update(state="not computed", reason="no test prediction file", n_resamples=None)
        rows.append(row)

    # recalibration
    for (job, stage), splits in sorted(have.items()):
        if is_tta(stage) or not (splits & set(TEST_SPLITS)):
            continue
        vs = validation_split(splits)
        row = base("recalibration", "linear map per answer fitted on validation", job, stage,
                   what_was_done="per answer target = a x prediction + b by least squares on the run's validation "
                                 "predictions, applied to test, clipped to [0, 1]",
                   reference="the same run, unmodified", validation_set=vs or "")
        rows.append(row)
        if vs is None:
            row.update(state="not computed", reason="no validation prediction file", n_resamples=None)
            continue
        v = _val(job, stage, vs)
        row.update(val_rmse_before=rmse(v, vs), val_rmse_after=rmse(apply_lines(v, lines[(job, stage)]), vs),
                   note="validation RMSE after is the fit's own error on the data it was fitted on; " + flattery(vs),
                   source=files([(job, stage, sp) for sp in (vs,) + TEST_SPLITS if sp in splits]))
        for split in TEST_SPLITS:
            if split in splits:
                p = load(job, stage, split)
                pairs.add(split, row, apply_lines(p, lines[(job, stage)]), p)

    # test-time augmentation, where its predictions are stored
    for job, stage, runs, reason, says in TTA:
        out = stage + TTA_SUFFIX
        row = base("test-time augmentation", "mean over the 8 flips and quarter-turns of the image", job, stage,
                   what_was_done="the 8 symmetries of the square applied to the image, each through the model's own "
                                 "evaluation path, outputs averaged",
                   reference="the same weights' stored predictions", note=says, gpu_hours=None)
        rows.append(row)
        if not runs:
            row.update(state="not run", reason=reason, n_resamples=None)
            continue
        got = have.get((job, out), set())
        if not got:
            row.update(state="not run yet", reason="runs after every later run is scored", n_resamples=None)
            continue
        vs = validation_split(got)
        row.update(validation_set=vs or "", gpu_hours=tta_hours(job, out),
                   source=files([(job, out, sp) for sp in predictions.SPLITS if sp in got]))
        if vs and vs in have.get((job, stage), set()):
            row.update(val_rmse_before=rmse(_val(job, stage, vs), vs), val_rmse_after=rmse(_val(job, out, vs), vs))
        for split in TEST_SPLITS:
            if split in got and split in have.get((job, stage), set()):
                pairs.add(split, row, load(job, out, split), load(job, stage, split))

    # combined pipeline, one row against the best single member and one against the plain ensemble
    name = chosen["chosen"]
    for against in ("best single member", "the ensemble without the projection"):
        row = base("combined", f"chosen ensemble then projection, against {against}", "ensemble", name or "",
                   what_was_done="the ensemble with the lowest RMSE on the 300 validation galaxies, then the projection of the consistency step",
                   validation_set="val", note=FLATTERED_300 + "; " + FLATTERED_POOL)
        rows.append(row)
        if not name:
            row.update(state="not computed", n_resamples=None,
                       reason="the ensemble is chosen when all six have a validation score; " +
                              "; ".join(f"{n}: {e['waiting']}" for n, e in ens.items() if e["waiting"]))
            continue
        e = ens[name]
        best = e["best_member"]
        mean_val = np.mean([_val(j, s, e["set"]) for j, s in e["members"]], axis=0)
        before_val = e["member_val"][best] if against == "best single member" else e["val_rmse"]
        row.update(members="; ".join(f"{j}/{s}" for j, s in e["members"]), validation_set=e["set"],
                   reference=(f"best single member by validation: {best[0]}/{best[1]}" if against == "best single member"
                              else f"ensemble {name} without the projection"),
                   val_rmse_before=before_val, val_rmse_after=rmse(project(mean_val), e["set"]),
                   source=files([(j, s, e["set"]) for j, s in e["members"]]))
        for split in TEST_SPLITS:
            if all(split in have.get(m, set()) for m in e["members"]):
                mean = np.mean([load(j, s, split) for j, s in e["members"]], axis=0)
                pairs.add(split, row, project(mean), load(*best, split) if against == "best single member" else mean)
            else:
                row.update(reason=f"a member has no {split} prediction file", state="computed where the files exist")

    pairs.finish()
    for row in rows:
        if row["state"].startswith("computed") and row.get("test_subset_rmse_after") is None and row.get("test_rmse_after") is None:
            row.update(state="not computed", n_resamples=None)
    analysis.write_csv("posttraining.csv", COLUMNS, rows)
    return rows


def tta_hours(job: str, stage: str):
    """GPU-hours of the augmented predictions, without the time to rebuild the model."""
    import json

    path = analysis.RESULTS / "jobs" / job / "tta" / f"{stage}.json"
    if not path.exists():
        return None
    seconds = json.loads(path.read_text()).get("elapsed_seconds")
    return None if seconds is None else seconds / 3600.0


def main():
    if not os.environ.get("GZ2_DIR"):
        print("GZ2_DIR is not set (the labels are needed): posttraining tables not rebuilt")
        return
    score(choose())


if __name__ == "__main__":
    main()
