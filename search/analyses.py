"""Tables that describe the stored predictions, as defined in ``results/protocol_analyses.md``.

    python -m search.analyses            all parts
    python -m search.analyses a1 a4      some of them (a1 to a8)

Reads ``results/`` and the Galaxy Zoo 2 labels (``GZ2_DIR``, from ``pixi run fetch-data``), and for A5 the positions
of the other campaigns (``GZ_EXTRA_DIR``). Writes CSV files to ``results/tables/``.

A set is one stored prediction file, an ensemble or the mean predictor. Cells are scored as in ``vlm/score.py``, and
every MSE is checked against that scorer to 1e-9. Intervals are 2.5 / 97.5 percentiles over 2,000 galaxy resamples.
The bootstrap of the ranking is in ``search/analysis.py``, that of the winner's choice in ``search/reselection.py``.
"""

from __future__ import annotations

import csv
import os
import sys
import warnings
from pathlib import Path

import numpy as np

from . import predictions
from . import job_folders

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")
TABLES = RESULTS / "tables"
PROTOCOL = "results/protocol_analyses.md"
SPLITS = {"test": "full test split", "test_subset": "test subset"}
TOL = 1e-9
MEAN_PREDICTOR = ("mean predictor", "train_answer_means")   # (job, stage)
N_BINS = (("1", 1, 1), ("2-4", 2, 4), ("5-9", 5, 9), ("10-19", 10, 19), ("20-39", 20, 39), ("40+", 40, 10 ** 9))


# labels

class Labels:
    """Labels of one split, in the order of ``predictions.ids(split)``.

    ``y`` (N, 30) is NaN where unasked. ``n`` (N, 30) has the votes behind each cell, ``votes`` (N, 10) the votes per
    question, ``asked`` the scored cells.
    """

    def __init__(self, split: str):
        import pyarrow.parquet as pq
        from vlm import data

        files = data._parquet_files("test")
        self.columns_in_file = len(pq.read_schema(files[0]).names)
        cols = ["id_str"] + data.FRACTION_COLUMNS + data.VOTES_COLUMNS
        table = {c: [] for c in cols}
        for f in files:
            t = pq.read_table(f, columns=cols)
            for c in cols:
                table[c].extend(t.column(c).to_pylist())
        row_of = {s: i for i, s in enumerate(table["id_str"])}
        if len(row_of) != len(table["id_str"]):
            raise AssertionError("duplicate ids in the test split")
        self.ids = predictions.ids(split)
        rows = np.array([row_of[s] for s in self.ids])
        # float32, as the scorer holds them
        self.y = np.stack([np.asarray(table[c], dtype=np.float32) for c in data.FRACTION_COLUMNS], 1)[rows].astype(np.float64)
        self.votes = np.stack([np.asarray(table[c], dtype=np.int64) for c in data.VOTES_COLUMNS], 1)[rows]
        self.n = np.empty_like(self.y)
        for j, sl in enumerate(data.QUESTION_SLICES.values()):
            self.n[:, sl] = self.votes[:, j:j + 1]
        self.asked = (self.n >= 1) & np.isfinite(self.y)
        if (np.isfinite(self.y) != (self.n >= 1)).any():
            raise AssertionError("a label is missing where its question had votes, or present where it had none")
        self.split = split
        self.y32 = self.y.astype(np.float32)


_LABELS: dict[str, Labels] = {}


def labels(split: str) -> Labels:
    if split not in _LABELS:
        _LABELS[split] = Labels(split)
    return _LABELS[split]


def question_of_answer() -> np.ndarray:
    from vlm.data import QUESTION_SLICES

    q = np.empty(30, dtype=int)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        q[sl] = j
    return q


def scopes():
    """(name, answer columns) for every question and for all 30 answers."""
    from vlm.data import QUESTION_SLICES

    return [(name, np.arange(30)[sl]) for name, sl in QUESTION_SLICES.items()] + [("all", np.arange(30))]



def filled(pred: np.ndarray) -> tuple[np.ndarray, int, int]:
    """(prediction as the scorer takes it, missing values, values outside [0, 1])"""
    from vlm.score import _uniform_fallback

    pred = np.asarray(pred, dtype=np.float64)
    finite = np.isfinite(pred)
    out = np.clip(np.where(finite, pred, _uniform_fallback()[None, :]), 0.0, 1.0)
    return out, int((~finite).sum()), int((finite & ((pred < 0) | (pred > 1))).sum())


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def ensemble_members() -> dict[str, list[tuple[str, str]]]:
    out = {}
    for r in read_csv(TABLES / "posttraining.csv"):
        if r.get("step") == "ensemble" and r.get("members"):
            out[r["variant"]] = [tuple(m.strip().split("/", 1)) for m in r["members"].split(";")]
    return out


def approach_rows() -> dict[tuple[str, str], dict]:
    rows = {}
    for r in read_csv(TABLES / "approaches.csv"):
        rows.setdefault((r["job"], r["stage"]), r)
    return rows


SUPERSEDED = "superseded: winner before the search was reopened"


def superseded(r: dict) -> bool:
    """Marks rows in the tables. No number depends on it."""
    return r.get("variant", "").startswith("superseded") or r.get("note", "").startswith("superseded")


class Set:
    def __init__(self, job, stage, approach, split, raw, kind, note=""):
        self.job, self.stage, self.approach, self.split, self.kind, self.note = job, stage, approach, split, kind, note
        self.f, self.n_missing, self.n_outside = filled(raw)
        self.finite = np.isfinite(np.asarray(raw, dtype=np.float64))

    @property
    def name(self):
        return f"{self.job}/{self.stage}"


SAME = {(r["job"], r["stage"], r["split"]): r["encoding"] for r in read_csv(RESULTS / "predictions" / "MANIFEST.csv")}


def sets_for(split: str, full_test_names: set | None = None) -> list[Set]:
    """Sets with a file for ``split``, without those in ``full_test_names``."""
    out, rows, members = [], approach_rows(), ensemble_members()
    for (job, stage), r in sorted(rows.items()):
        if job == "ensemble":
            continue
        if not predictions.have(job, stage, split):
            continue
        if full_test_names is not None and f"{job}/{stage}" in full_test_names:
            continue
        enc = SAME.get((job, stage, split), "")
        note = f"stored once: {enc}" if enc.startswith("same as") else ""
        approach = r["approach"]
        if superseded(r):
            note, approach = "; ".join(x for x in (SUPERSEDED, note) if x), f"{approach} ({SUPERSEDED})"
        out.append(Set(job, stage, approach, split, predictions.load(job, stage, split), "stored predictions", note))
    for name, ms in sorted(members.items()):
        if f"ensemble/{name}" in (full_test_names or set()):
            continue
        if ms and all(predictions.have(j, s, split) for j, s in ms):
            mean = np.mean([filled(predictions.load(j, s, split))[0] for j, s in ms], axis=0)
            out.append(Set("ensemble", name, "ensemble (post-training step)", split, mean,
                           "ensemble: plain mean of the members as the scorer takes them",
                           "members: " + "; ".join(f"{j}/{s}" for j, s in ms)))
    if full_test_names is None or "/".join(MEAN_PREDICTOR) not in full_test_names:
        from vlm.data import train_answer_means

        means = np.tile(train_answer_means().astype(np.float64), (len(predictions.ids(split)), 1))
        out.append(Set(*MEAN_PREDICTOR, "mean predictor", split, means,
                       "every galaxy gets the per-answer mean vote fraction of the training split"))
    return out


def check_scorer(s: Set, lab: Labels, mse: float) -> None:
    from vlm.score import score

    r = score(s.f, lab.y32, lab.votes)["rmse"]
    if not abs(r * r - mse) <= TOL:
        raise AssertionError(f"{s.name} on {lab.split}: MSE {mse!r} here, frozen scorer {r * r!r}")


def common(split: str, n_galaxies: int) -> dict:
    return {"split": SPLITS[split], "n_galaxies": n_galaxies, "decided_after_test_scores_seen": "yes", "protocol": PROTOCOL}


def write_csv(name: str, columns: list[str], rows: list[dict]) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / name
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})
    print(f"wrote results/tables/{name}: {len(rows)} rows")
    return path


class Sliced(Set):
    """A full-test set cut to the test subset."""

    def __init__(self, s: Set, rows: np.ndarray):
        self.job, self.stage, self.approach, self.split, self.kind = s.job, s.stage, s.approach, "test_subset", s.kind
        self.note = "; ".join(x for x in (s.note, "its full-test predictions on the galaxies of the test subset") if x)
        self.f, self.finite = s.f[rows], s.finite[rows]
        self.n_missing, self.n_outside = int((~self.finite).sum()), s.n_outside


def main_splits():
    """(split, sets, names of the sets that get rows) for both test splits.

    On the test subset, sets with a full-test file get no row and count only for F_hi.
    """
    full = sets_for("test")
    names = {s.name for s in full}
    where = {g: i for i, g in enumerate(predictions.ids("test"))}
    rows = np.array([where[g] for g in predictions.ids("test_subset")])
    only = sets_for("test_subset", names)
    return [("test", full, names), ("test_subset", [Sliced(s, rows) for s in full] + only, {s.name for s in only})]



# galaxy bootstrap

SEED = 20180406      # the same draws for all sets of a split, so differences are paired
N_RESAMPLES = 2000
INF = 10 ** 9
STRATA = (("C", 1, INF), ("C1", 1, 1), ("C2-9", 2, 9), ("C10+", 10, INF))
FLOOR_NAME = "counting-noise floor (binomial lower bound)"
LABEL_NOTE = ("labels are the raw vote fractions <question>-gz2_<answer>_fraction (integer counts that add up to n, "
              "divided by n; stored as float32); n = <question>-gz2_total-votes, the volunteers whose earlier answers "
              "led to the question; the dataset card: 'a key counting the volunteer votes for each answer' and 'each "
              "galaxy and each question can have very different total numbers of votes'")


def draws(n_galaxies: int, n_resamples: int = N_RESAMPLES, seed: int = SEED) -> np.ndarray:
    """(n_resamples, n_galaxies): how often each galaxy is drawn."""
    rng = np.random.default_rng(seed)
    w = np.empty((n_resamples, n_galaxies))
    for b in range(n_resamples):
        w[b] = np.bincount(rng.integers(0, n_galaxies, n_galaxies), minlength=n_galaxies)
    return w


class Sums:
    """Totals of per-galaxy columns, on the full sample and per resample (W @ column), multiplied in chunks."""

    CHUNK = 256

    def __init__(self, w: np.ndarray):
        self.w, self.keys, self.pending = w, {}, []
        self.point_parts, self.boot_parts = [], []

    def add(self, key, per_galaxy: np.ndarray):
        if key in self.keys:
            raise AssertionError(f"column {key!r} added twice")
        self.keys[key] = len(self.keys)
        self.pending.append(np.asarray(per_galaxy, dtype=np.float64))
        if len(self.pending) == self.CHUNK:
            self._flush()

    def _flush(self):
        if self.pending:
            x = np.stack(self.pending, 1)
            self.point_parts.append(x.sum(0))
            self.boot_parts.append(self.w @ x)
            self.pending = []

    def run(self):
        self._flush()
        self.point = np.concatenate(self.point_parts)
        self.boot = np.concatenate(self.boot_parts, 1)
        self.point_parts = self.boot_parts = None

    def __call__(self, key):
        """(full-sample total, total per resample)"""
        i = self.keys[key]
        return self.point[i], self.boot[:, i]


def rankdata(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Ranks along the last axis, 1 = smallest, ties averaged."""
    x = np.asarray(x, dtype=np.float64)
    less = (x[..., None, :] < x[..., :, None]).sum(-1)
    same = (x[..., None, :] == x[..., :, None]).sum(-1)
    return less + (same + 1) / 2


SUBSET_PASS_NOTE = ("on the test subset, a set that has a full-test file enters (in the minimum of F_hi) with its "
                    "full-test pass cut to the subset's galaxies, from the moment that pass exists, in place of its own "
                    "test-subset pass; two passes of the same program differ, so test-subset values and bounds that "
                    "depend on F_hi can move when that happens")


def subset_pass_note(split: str) -> str:
    return "; " + SUBSET_PASS_NOTE if split == "test_subset" else ""


_ENSEMBLE_CUT: dict[str, tuple[int, list[str]]] = {}


def ensemble_cut_difference(name: str) -> tuple[int, list[str]]:
    """Members of ensemble ``name`` whose full-test pass, cut to the subset, differs from their own subset file.

    Returns the number of galaxies affected and the members.
    """
    if name not in _ENSEMBLE_CUT:
        where = {g: i for i, g in enumerate(predictions.ids("test"))}
        idx = np.array([where[g] for g in predictions.ids("test_subset")])
        differs, who = np.zeros(len(idx), bool), []
        for j, st in ensemble_members().get(name, []):
            own = np.asarray(predictions.load(j, st, "test_subset"), dtype=np.float64)
            cut = np.asarray(predictions.load(j, st, "test"), dtype=np.float64)[idx]
            d = ~((own == cut) | (np.isnan(own) & np.isnan(cut))).all(1)
            if d.any():
                who.append(f"{j}/{st}")
            differs |= d
        _ENSEMBLE_CUT[name] = (int(differs.sum()), who)
    return _ENSEMBLE_CUT[name]


def ensemble_cut_note(split: str, set_names) -> str:
    """Says that an ensemble here is cut from full-test predictions, unlike in ``posttraining.csv``."""
    if split != "test_subset":
        return ""
    out = []
    for name in sorted({n for n in set_names if n.startswith("ensemble/")}):
        ms = ensemble_members().get(name.split("/", 1)[1], [])
        if not ms or not all(predictions.have(j, st, "test") for j, st in ms):
            continue
        k, who = ensemble_cut_difference(name.split("/", 1)[1])
        out.append(f"in the minimum of F_hi, {name} is the mean of its members' full-test passes cut to the subset's galaxies, while "
                   "search/posttraining.py (posttraining.csv) and ensemble_algebra.csv build it on the subset from the "
                   "members' own test-subset files; "
                   + (f"the two differ in {k} galaxies (members {', '.join(who)})" if k else "the two agree on every galaxy"))
    return "".join("; " + x for x in out)


def undrawn_stratum_note(count_b: np.ndarray, value_b: np.ndarray) -> str:
    """Note for a stratum that some resamples miss. The interval leaves those out, since the mean is 0/0."""
    empty = np.asarray(count_b) == 0
    if (~np.isfinite(value_b) & ~empty).any():
        raise AssertionError("a resampled stratum mean is not finite in a resample that draws its cells")
    if not empty.any():
        return ""
    return (f"; {int(empty.sum())} of {len(empty)} resamples draw none of this stratum's cells: there its mean is "
            "undefined and they are left out, so the interval is conditional on the stratum being drawn")


def ci(boot: np.ndarray) -> tuple[float, float]:
    v = np.asarray(boot, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def with_ci(row: dict, name: str, point, boot) -> None:
    row[name] = float(point)
    row[name + "_lo"], row[name + "_hi"] = ci(boot)


def ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(num, dtype=np.float64) / np.asarray(den, dtype=np.float64)


def close(a: float, b: float, what: str) -> None:
    if not abs(a - b) <= TOL * max(abs(a), abs(b), 1e-300):
        raise AssertionError(f"{what}: {a!r} against {b!r}")


def stratum_mask(lab: Labels, lo: int, hi: int) -> np.ndarray:
    return lab.asked & (lab.n >= lo) & (lab.n <= hi)


def floor_cells(lab: Labels) -> np.ndarray:
    """y(1-y)/(n-1) per scored cell. Cells with n = 1 add 0, so F_lo is too low there."""
    y, n = np.where(lab.asked, lab.y, 0.0), lab.n
    return np.where(lab.asked & (n >= 2), y * (1 - y) / np.maximum(n - 1, 1), 0.0)


def squared_errors(s: Set, lab: Labels) -> np.ndarray:
    return np.where(lab.asked, (s.f - np.where(lab.asked, lab.y, 0.0)) ** 2, 0.0)


def first_comparison_finals() -> set[str]:
    """Stages with a full-test RMSE in their job's record, later runs left out (the rule of ``search/analysis.py``)."""
    import re

    from . import analysis

    out = set()
    for job, j in analysis.jobs().items():
        later = j.get("later_stages") or {}
        for key, v in (j.get("numbers") or {}).items():
            m = re.fullmatch(r"(\w+?)_full_test_rmse", key)
            if m and v is not None and not any(m.group(1) in (f"{s}_kept", f"{s}_last") for s in later):
                out.add(f"{job}/{m.group(1)}")
    return out


FINALS_RULE = "rule: every stage with a full-test RMSE in its job's record"
FINALS_LIST = "list: the 17 finals named after 'i.e.'"
FINALS_NOTE = ("A1 addendum: the protocol's rule (every stage with a full-test RMSE in its job's record) and the list "
               "after its 'i.e.' (the stage f of each job, qwen35-08b/f_second_start, the three scored weights of the "
               "baseline) named the same sets when written and no longer do; both are ranked, on the same galaxy "
               "resamples and seeds, the seed-term draws taken for the sets ranked in each reading")


def places_agree(rank_rule: dict, rank_list: dict) -> int:
    """How many leading places name the same sets in both rankings."""
    k = 0
    for place, name in enumerate(sorted(rank_list, key=rank_list.get), 1):
        if rank_list[name] != place or rank_rule.get(name) != place:
            break
        k = place
    return k


def listed_finals(finals) -> set[str]:
    """The 17 finals the protocol lists by name (A1 addendum)."""
    return {n for n in finals if n.split("/", 1)[1] == "f" or n == "qwen35-08b/f_second_start"
            or n.startswith("baseline/")}


# A1: counting-noise floor (binomial lower bound)

def rank_bootstrap_rows(split: str, N: int, names, fin: list[str], mse_c: dict, finals_reading: str) -> list[dict]:
    """Rank bootstrap of ``fin`` on C and, post hoc, on C10+.

    Reading a resamples galaxies. b1 and b2 add a training-seed term (Revision 2, gap 2).
    """
    rows = []
    extra_note = "" if finals_reading == FINALS_RULE else "; " + FINALS_NOTE
    for which, idx, label in (("C", (0, 1), ""), ("C10+", (2, 3), "post hoc")) if fin else ():
        pts = np.array([mse_c[n][idx[0]] for n in fin])
        bts = np.stack([mse_c[n][idx[1]] for n in fin], 1)
        rp, rb = rankdata(pts), rankdata(bts, axis=1)
        for i, n in enumerate(fin):
            lo_r, hi_r = np.percentile(rb[:, i], [2.5, 97.5])
            rows.append(dict(common(split, N), cells=which, label=label, final=n, n_finals=len(fin),
                             mse=float(pts[i]), rmse=float(np.sqrt(pts[i])), rank=float(rp[i]),
                             rank_lo=float(lo_r), rank_hi=float(hi_r), share_rank_1=float(np.mean(rb[:, i] == 1)),
                             reading="a: galaxy resampling only", finals_reading=finals_reading, n_ranked=len(fin),
                             note="rank 1 = lowest MSE; ties take the average rank; re-ranked in every "
                                  "galaxy resample" + extra_note))
        z = np.random.default_rng(SEED + 1).standard_normal(bts.shape)
        for reading, pairs in seed_pairs(names).items():
            if not pairs:
                continue
            d = np.array([np.sqrt(mse_c[a][idx[0]]) - np.sqrt(mse_c[b][idx[0]]) for a, b in pairs])
            s_seed = float(np.sqrt(np.mean(d ** 2 / 2)))
            rbs = rankdata(np.sqrt(bts) + s_seed * z, axis=1)
            for i, n in enumerate(fin):
                lo_r, hi_r = np.percentile(rbs[:, i], [2.5, 97.5])
                rows.append(dict(
                    common(split, N), cells=which, label=label, final=n, n_finals=len(fin), mse=float(pts[i]),
                    rmse=float(np.sqrt(pts[i])), rank=float(rp[i]), rank_lo=float(lo_r), rank_hi=float(hi_r),
                    share_rank_1=float(np.mean(rbs[:, i] == 1)), reading=reading, s_seed=s_seed,
                    n_seed_pairs=len(pairs), seed_pairs="; ".join(f"{a} | {b}" for a, b in pairs),
                    seed_pair_rmse_differences="; ".join(f"{x:.6f}" for x in d),
                    finals_reading=finals_reading, n_ranked=len(fin),
                    note=SEED_NOTE + ("; degrees of freedom 4" if reading.startswith("b1") else
                                      "; 8 pairs, kept and last of the same runs, not independent: 8 is the count "
                                      "of pairs, not of independent degrees of freedom") + extra_note))
    return rows


def a1(split_sets, finals: set[str] | None = None, n_resamples: int = N_RESAMPLES) -> list[Path]:
    floor_rows, model_rows, vote_rows, rank_rows, od_rows = [], [], [], [], []
    for split, sets, row_names in split_sets:
        lab = labels(split)
        N = len(lab.ids)
        w = draws(N, n_resamples)
        est = floor_cells(lab)
        strata = {name: stratum_mask(lab, lo, hi) for name, lo, hi in STRATA}
        bins = {name: stratum_mask(lab, lo, hi) for name, lo, hi in N_BINS[1:]}
        groups = {**strata, **bins}
        qs = scopes()
        sums = Sums(w)
        for qname, cols in qs:
            for gname, m in groups.items():
                mq = np.zeros_like(m)
                mq[:, cols] = m[:, cols]
                sums.add(("cnt", qname, gname), mq.sum(1))
                sums.add(("flo", qname, gname), (est * mq).sum(1))
        sums.add(("nsum",), (lab.n * lab.asked).sum(1))
        se = {}
        for s in sets:
            e = squared_errors(s, lab)
            check_scorer(s, lab, float(e[lab.asked].sum() / lab.asked.sum()))
            se[s.name] = e
            for gname in ("C", "C2-9", "C10+"):
                sums.add(("se", s.name, "all", gname), (e * strata[gname]).sum(1))
            for qname, cols in qs:
                sums.add(("se", s.name, qname, "C1"), (e[:, cols] * strata["C1"][:, cols]).sum(1))
            sums.add(("nse", s.name), (e * lab.n * lab.asked).sum(1))
        best = None
        if split == "test":
            stored = [s for s in sets if s.kind == "stored predictions"]
            best = min(stored, key=lambda s: se[s.name][lab.asked].sum())
            for qname, cols in qs:
                for gname, m in {"1": strata["C1"], **bins}.items():
                    sums.add(("best", qname, gname), (se[best.name][:, cols] * m[:, cols]).sum(1))
            od_groups = overdispersion_groups(lab, best, se[best.name], sums)
        se = None
        sums.run()

        # F_lo and F_hi. F_hi gives the n = 1 cells the lowest MSE any set has on them
        names = [s.name for s in sets]
        f_hi_parts = {}
        for qname, _ in qs:
            c1, c1b = sums(("cnt", qname, "C1"))
            if not c1:
                continue   # no n = 1 cells, so F_hi = F_lo
            mse_c1 = np.array([sums(("se", n, qname, "C1"))[0] for n in names]) / c1
            boot_c1 = ratio(np.stack([sums(("se", n, qname, "C1"))[1] for n in names], 1), c1b[:, None])
            k = int(np.argmin(mse_c1))
            with warnings.catch_warnings():   # all NaN when a resample has no n = 1 cell
                warnings.simplefilter("ignore", RuntimeWarning)
                f_hi_parts[qname] = (names[k], mse_c1[k], np.nanmin(boot_c1, 1), boot_c1[:, k])
        for qname, _ in qs:
            for gname in groups:
                cnt, cntb = sums(("cnt", qname, gname))
                if not cnt:
                    continue
                flo, flob = sums(("flo", qname, gname))
                lo_p, lo_b = flo / cnt, ratio(flob, cntb)
                row = dict(common(split, N), floor=FLOOR_NAME, question=qname, stratum=gname, n_cells=int(cnt))
                with_ci(row, "F_lo", lo_p, lo_b)
                row["F_lo_rmse"] = float(np.sqrt(lo_p))
                if gname in ("C", "C1") and qname in f_hi_parts:
                    c1, c1b = sums(("cnt", qname, "C1"))
                    mset, mmin, minb_a, minb_b = f_hi_parts[qname]
                    hi_p = lo_p + c1 / cnt * mmin
                    row.update(share_cells_n1=float(c1 / cnt), F_hi_set=mset)
                    with_ci(row, "F_hi", hi_p, lo_b + ratio(c1b, cntb) * minb_a)
                    row["F_hi_fixed_set_lo"], row["F_hi_fixed_set_hi"] = ci(lo_b + ratio(c1b, cntb) * minb_b)
                else:
                    row.update(share_cells_n1=0.0, F_hi=lo_p, F_hi_lo=row["F_lo_lo"], F_hi_hi=row["F_lo_hi"],
                               F_hi_fixed_set_lo=row["F_lo_lo"], F_hi_fixed_set_hi=row["F_lo_hi"],
                               F_hi_set="(no n = 1 cells: F_hi = F_lo)")
                row["F_hi_rmse"] = float(np.sqrt(row["F_hi"]))
                row["note"] = (LABEL_NOTE + "; F_hi_lo/F_hi_hi: the minimum over sets taken again in every resample; "
                               "F_hi_fixed_set_lo/hi: the set fixed to the full-sample minimiser"
                               + ("; the minimum is over every set on the split, the full-test sets restricted to the "
                                  "subset's galaxies included" if split == "test_subset" else "")
                               + subset_pass_note(split)
                               + ensemble_cut_note(split, [row["F_hi_set"]])
                               + undrawn_stratum_note(cntb, lo_b))
                floor_rows.append(row)
        # parts must add up to the totals
        tot_cnt, tot_flo = sums(("cnt", "all", "C"))[0], sums(("flo", "all", "C"))[0]
        close(sum(sums(("flo", q, "C"))[0] for q, _ in qs if q != "all"), tot_flo, f"{split}: floor over questions")
        close(sum(sums(("flo", "all", g))[0] for g in ("C1", "C2-9", "C10+")), tot_flo, f"{split}: floor over strata")
        close(sum(sums(("cnt", q, "C"))[0] for q, _ in qs if q != "all"), tot_cnt, f"{split}: cells over questions")
        close(tot_cnt, float(lab.asked.sum()), f"{split}: cells")

        cnt = {g: sums(("cnt", "all", g)) for g in strata}
        flo_p, flo_b = tot_flo / tot_cnt, ratio(sums(("flo", "all", "C"))[1], cnt["C"][1])
        mset, mmin, minb_a, minb_b = f_hi_parts["all"]
        share1_p, share1_b = cnt["C1"][0] / tot_cnt, ratio(cnt["C1"][1], cnt["C"][1])
        fhi_p, fhi_a, fhi_b = flo_p + share1_p * mmin, flo_b + share1_b * minb_a, flo_b + share1_b * minb_b
        mean_name = "/".join(MEAN_PREDICTOR)
        mse_c = {}
        for s in sets:
            parts = {g: sums(("se", s.name, "all", g)) for g in ("C", "C2-9", "C10+")}
            parts["C1"] = sums(("se", s.name, "all", "C1"))
            close(sum(parts[g][0] for g in ("C1", "C2-9", "C10+")), parts["C"][0], f"{s.name} on {split}: strata")
            close(sum(sums(("se", s.name, q, "C1"))[0] for q, _ in qs if q != "all"), parts["C1"][0],
                  f"{s.name} on {split}: n = 1 cells over questions")
            mse_c[s.name] = (parts["C"][0] / cnt["C"][0], ratio(parts["C"][1], cnt["C"][1]),
                             parts["C10+"][0] / cnt["C10+"][0], ratio(parts["C10+"][1], cnt["C10+"][1]))
        mp, mb = mse_c[mean_name][0], mse_c[mean_name][1]
        for s in sets:
            if s.name not in row_names:
                continue
            row = dict(common(split, N), set=s.name, job=s.job, stage=s.stage, approach=s.approach, kind=s.kind,
                       floor=FLOOR_NAME, n_cells=int(tot_cnt))
            for g in ("C", "C1", "C2-9", "C10+"):
                sp, sb = sums(("se", s.name, "all", g))
                cp, cb = cnt[g]
                with_ci(row, f"mse_{g}", sp / cp, ratio(sb, cb))
                with_ci(row, f"rmse_{g}", np.sqrt(sp / cp), np.sqrt(ratio(sb, cb)))
                if g != "C":
                    tp, tb = sums(("se", s.name, "all", "C"))
                    with_ci(row, f"share_sq_error_{g}", sp / tp, ratio(sb, tb))
            p, b = mse_c[s.name][:2]
            row.update(F_lo=flo_p, F_hi=fhi_p, F_hi_set=mset)
            with_ci(row, "excess_lo", np.sqrt(max(p - fhi_p, 0)), np.sqrt(np.maximum(b - fhi_a, 0)))
            row["excess_lo_fixed_set_lo"], row["excess_lo_fixed_set_hi"] = ci(np.sqrt(np.maximum(b - fhi_b, 0)))
            with_ci(row, "excess_hi", np.sqrt(max(p - flo_p, 0)), np.sqrt(np.maximum(b - flo_b, 0)))
            with_ci(row, "gap_closed_F_hi", (mp - p) / (mp - fhi_p), ratio(mb - b, mb - fhi_a))
            row["gap_closed_F_hi_fixed_set_lo"], row["gap_closed_F_hi_fixed_set_hi"] = ci(ratio(mb - b, mb - fhi_b))
            with_ci(row, "gap_closed_F_lo", (mp - p) / (mp - flo_p), ratio(mb - b, mb - flo_b))
            np_, nb = sums(("nse", s.name))
            dp, db = sums(("nsum",))
            with_ci(row, "rmse_n_weighted", np.sqrt(np_ / dp), np.sqrt(ratio(nb, db)))
            row.update(mse_mean_predictor=mp, n_missing=s.n_missing,
                       marked="has values that were not numbers (scored as 1/k)" if s.n_missing else "",
                       below_F_lo="yes" if p < flo_p else "", below_F_hi="yes" if p < fhi_p else "",
                       note="; ".join(x for x in (s.note, "excess_lo uses F_hi, excess_hi uses F_lo; *_fixed_set: F_hi "
                                                  "with the set fixed to the full-sample minimiser") if x)
                       + subset_pass_note(split) + ensemble_cut_note(split, [mset]))
            model_rows.append(row)

        if split != "test":
            continue
        # ranks under both readings of the A1 addendum
        rule_fin = sorted(n for n in names if n in (finals or set()))
        new_rows = []
        for finals_reading, fin in ((FINALS_RULE, rule_fin), (FINALS_LIST, sorted(listed_finals(rule_fin)))):
            new_rows += rank_bootstrap_rows(split, N, names, fin, mse_c, finals_reading)
        agree = {}
        for which in ("C", "C10+"):
            point = {fr: {r["final"]: r["rank"] for r in new_rows if r["cells"] == which and r["finals_reading"] == fr
                          and r["reading"].startswith("a:")} for fr in (FINALS_RULE, FINALS_LIST)}
            agree[which] = places_agree(point[FINALS_RULE], point[FINALS_LIST])
        for r in new_rows:
            if r["finals_reading"] == FINALS_RULE:
                r["note"] += (f"; ranked among the {r['n_ranked']} sets of the rule's reading (every stage with a "
                              "full-test RMSE in its job's record)")
            r["note"] += (f"; the two readings of the finals (A1 addendum) name the same sets at places 1 to "
                          f"{agree['C']} on C and 1 to {agree['C10+']} on C10+")
        rank_rows += new_rows
        for qname, _ in qs:
            for gname in ("1",) + tuple(bins):
                c, cb = sums(("cnt", qname, "C1" if gname == "1" else gname))
                if not c:
                    continue
                bp, bb = sums(("best", qname, gname))
                row = dict(common(split, N), floor=FLOOR_NAME, question=qname, n_bin=gname, n_cells=int(c),
                           best_set=best.name)
                with_ci(row, "best_set_mse", bp / c, ratio(bb, cb))
                if gname != "1":
                    fp, fb = sums(("flo", qname, gname))
                    with_ci(row, "F_lo", fp / c, ratio(fb, cb))
                    with_ci(row, "best_minus_floor", bp / c - fp / c, ratio(bb, cb) - ratio(fb, cb))
                row["note"] = ("n = 1: no floor estimate, MSE only; " if gname == "1" else "") + \
                    "best set = the stored set with the lowest RMSE on C of the full test split (chosen on test)" + \
                    undrawn_stratum_note(cb, ratio(bb, cb))
                vote_rows.append(row)
        od_rows += overdispersion_rows(split, N, best, od_groups, sums, qs)

    floor_cols = ["split", "n_galaxies", "floor", "question", "stratum", "n_cells", "share_cells_n1", "F_lo", "F_lo_lo",
                  "F_lo_hi", "F_lo_rmse", "F_hi", "F_hi_lo", "F_hi_hi", "F_hi_fixed_set_lo", "F_hi_fixed_set_hi",
                  "F_hi_rmse", "F_hi_set", "note", "decided_after_test_scores_seen", "protocol"]
    model_cols = ["set", "job", "stage", "approach", "kind", "split", "n_galaxies", "floor", "n_cells"]
    for g in ("C", "C1", "C2-9", "C10+"):
        for q in ("mse", "rmse"):
            model_cols += [f"{q}_{g}", f"{q}_{g}_lo", f"{q}_{g}_hi"]
    for g in ("C1", "C2-9", "C10+"):
        model_cols += [f"share_sq_error_{g}", f"share_sq_error_{g}_lo", f"share_sq_error_{g}_hi"]
    model_cols += ["F_lo", "F_hi", "F_hi_set", "excess_lo", "excess_lo_lo", "excess_lo_hi", "excess_lo_fixed_set_lo",
                   "excess_lo_fixed_set_hi", "excess_hi", "excess_hi_lo", "excess_hi_hi", "mse_mean_predictor",
                   "gap_closed_F_hi", "gap_closed_F_hi_lo", "gap_closed_F_hi_hi", "gap_closed_F_hi_fixed_set_lo",
                   "gap_closed_F_hi_fixed_set_hi", "gap_closed_F_lo", "gap_closed_F_lo_lo", "gap_closed_F_lo_hi",
                   "rmse_n_weighted", "rmse_n_weighted_lo", "rmse_n_weighted_hi", "below_F_lo", "below_F_hi",
                   "n_missing", "marked", "note", "decided_after_test_scores_seen", "protocol"]
    vote_cols = ["split", "n_galaxies", "floor", "question", "n_bin", "n_cells", "F_lo", "F_lo_lo", "F_lo_hi", "best_set",
                 "best_set_mse", "best_set_mse_lo", "best_set_mse_hi", "best_minus_floor", "best_minus_floor_lo",
                 "best_minus_floor_hi", "note", "decided_after_test_scores_seen", "protocol"]
    rank_cols = ["split", "n_galaxies", "cells", "label", "final", "n_finals", "mse", "rmse", "rank", "rank_lo", "rank_hi",
                 "share_rank_1", "reading", "s_seed", "n_seed_pairs", "seed_pairs", "seed_pair_rmse_differences", "note",
                 "decided_after_test_scores_seen", "protocol", "finals_reading", "n_ranked"]
    return [write_csv("noise_floor.csv", floor_cols, floor_rows), write_csv("noise_floor_by_model.csv", model_cols, model_rows),
            write_csv("noise_floor_by_votes.csv", vote_cols, vote_rows), write_csv("rank_bootstrap.csv", rank_cols, rank_rows),
            write_csv("overdispersion.csv", OD_COLS, od_rows)]


SEED_NOTE = ("Revision 2, gap 2 (a view chosen after the Revision 1 numbers were known): the galaxy resamples of "
             "reading a, plus an independent normal shift of each final's RMSE in each resample with standard deviation "
             "s_seed (numpy default_rng(20180407)); s_seed^2 = mean over the same-recipe seed pairs of d^2 / 2, d the "
             "difference of the two seeds' RMSE on these cells of the full test split; assumes the other models vary "
             "between seeds as these two recipes (CNN and transformer) do; not measured for them")


def seed_pairs(names) -> dict[str, list[tuple[str, str]]]:
    """Pairs of runs that differ only in the seed: b1 kept weights, b2 kept and last."""
    pairs = [(a, b) for a in sorted(names) for b in sorted(names) if "_seed1_" in a and same_recipe(a, b)]
    kept = [p for p in pairs if not p[0].endswith("_last")]
    return {"b1: with a seed term from the kept-weight seed pairs": kept,
            "b2: with a seed term from all seed pairs (kept and last)": pairs}


# A1: are votes more variable than binomial?

N_PRED_STRATA = 10
OD_STATS = ("one", "x", "xx", "se", "xse", "expected")
OD_COLS = ["split", "n_galaxies", "level", "question", "answer", "pred_stratum", "best_set", "n_cells", "pred_min",
           "pred_max", "slope", "expected", "ratio", "ratio_lo", "ratio_hi", "note", "decided_after_test_scores_seen",
           "protocol"]


def overdispersion_groups(lab: Labels, best: Set, se: np.ndarray, sums: Sums) -> list[dict]:
    """Sums for the slope of the squared error on 1/n. The binomial model expects y(1-y)n/(n-1).

    Each answer's cells with n >= 2 form 10 equal-count strata by the best set's prediction.
    """
    out = []
    N = len(lab.ids)
    for a in range(30):
        g = np.flatnonzero(lab.asked[:, a] & (lab.n[:, a] >= 2))
        if not len(g):
            continue
        f = best.f[g, a]
        order = np.lexsort((g, f))
        for k, part in enumerate(np.array_split(order, N_PRED_STRATA)):
            if not len(part):
                continue
            gg = g[part]
            n = lab.n[gg, a]
            y = lab.y[gg, a]
            x = 1.0 / n
            e = se[gg, a]
            vals = {"one": np.ones_like(x), "x": x, "xx": x * x, "se": e, "xse": x * e, "expected": y * (1 - y) * n / (n - 1)}
            for st in OD_STATS:
                sums.add(("od", a, k, st), np.bincount(gg, weights=vals[st], minlength=N))
            out.append({"answer": a, "stratum": k, "pred_min": float(f[part].min()), "pred_max": float(f[part].max())})
    return out


def _slope(s):
    one, x, xx, se, xse = (s[k] for k in ("one", "x", "xx", "se", "xse"))
    sxx = xx - x * x / one
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sxx > 1e-15 * np.maximum(xx, 1e-300), (xse - x * se / one) / sxx, np.nan)


def overdispersion_rows(split, N, best, groups, sums, qs) -> list[dict]:
    from vlm.data import FRACTION_COLUMNS

    qa = question_of_answer()
    qnames = [q for q, _ in qs if q != "all"]
    rows, acc = [], {}
    for gr in groups:
        a, k = gr["answer"], gr["stratum"]
        pt = {st: np.float64(sums(("od", a, k, st))[0]) for st in OD_STATS}
        bt = {st: sums(("od", a, k, st))[1] for st in OD_STATS}
        sp, sb = _slope(pt), _slope(bt)
        exp_p = pt["expected"] / pt["one"]
        rows.append(dict(common(split, N), level="answer x prediction stratum", question=qnames[qa[a]],
                         answer=FRACTION_COLUMNS[a], pred_stratum=k + 1, best_set=best.name, n_cells=int(pt["one"]),
                         pred_min=gr["pred_min"], pred_max=gr["pred_max"], slope=float(sp), expected=float(exp_p),
                         ratio=float(sp / exp_p) if exp_p else "",
                         note="slope of the cell squared error on 1/n (least squares with an intercept, n >= 2); "
                              "expected = mean of y(1-y)n/(n-1); above 1: votes more variable than binomial"))
        for key in (qnames[qa[a]], "all"):
            num_p, den_p, num_b, den_b = acc.get(key, (0.0, 0.0, 0.0, 0.0))
            if np.isfinite(sp):   # no slope when all n are the same
                num_p, den_p = num_p + pt["one"] * sp, den_p + pt["expected"]
                num_b = num_b + np.where(np.isfinite(sb), bt["one"] * sb, np.nan)
                den_b = den_b + np.where(np.isfinite(sb), bt["expected"], np.nan)
            acc[key] = (num_p, den_p, num_b, den_b)
    for key in qnames + ["all"]:
        if key not in acc:
            continue
        num_p, den_p, num_b, den_b = acc[key]
        row = dict(common(split, N), level="question" if key != "all" else "all answers", question=key,
                   best_set=best.name, note="ratio = sum over strata of cells x slope / sum of y(1-y)n/(n-1); "
                   "n follows the decision tree, so it can go with the galaxy's appearance: within a stratum of the "
                   "prediction that link is weakened, not removed; a resample in which a stratum has no slope is left out")
        with_ci(row, "ratio", num_p / den_p, ratio(num_b, den_b))
        rows.append(row)
    return rows


# A2: error decomposition, own constant, signal, parsing, calibration

TEXT_STAGES = ("o", "d", "b", "p", "t", "p_superseded")   # stages that answer in generated text
ARGMAX_NOTE = ("Revision 2 (a view chosen after the Revision 1 numbers were known): top answer = largest predicted "
               "fraction after the scorer's fill and clip, against the answer with the most votes, on galaxies with "
               "n >= 10 on the question; ties to the first-listed answer on both sides (search/approaches.py "
               "top_answer_metrics); *_ties_left_out: galaxies with a tied top vote left out")
CONSTANT_WITHIN = 0.002   # RMSE margin, as in collapsed_to_constant
N_CAL_BINS = 21           # centred on k/20, k = 0..20
PARSE_RULE = ("vlm/prompts.py parse_answer: 'Read a reply into a 30-vector of fractions. Anything unreadable stays "
              "NaN.' (per question a line '<question>: ...' with every answer named as '<answer>=<number>' or "
              "'<answer>: <number>', or exactly as many numbers as answers; numbers are percentages unless all are "
              "<= 1 and one has a decimal point)")
FILL_RULE = ("vlm/score.py: a value that is not finite becomes 1/k for a question of k answers (_uniform_fallback), "
             "then every value is clipped to [0, 1]")


def moments(sf, sff, sfy, sy, syy, n):
    """Population moments over the cells of one answer."""
    with np.errstate(divide="ignore", invalid="ignore"):
        mf, my = sf / n, sy / n
        vf = np.maximum(sff / n - mf * mf, 0.0)
        vy = np.maximum(syy / n - my * my, 0.0)
        cov = sfy / n - mf * my
    return mf, my, vf, vy, cov


def constant_in_resample(w: np.ndarray, undrawn: np.ndarray, f: np.ndarray, asked: np.ndarray,
                         flat: np.ndarray) -> np.ndarray:
    """(B, 30): True where the drawn cells of an answer are constant although the answer varies over the split.

    Its r is undefined there. ``w`` holds the draws, ``undrawn`` (B, 30) the asked cells left out. For the most frequent
    value a count of the other drawn cells decides. Another value is possible only when many cells are undrawn, and
    those resamples are compared directly.
    """
    out = np.zeros(undrawn.shape, dtype=bool)
    for a in np.where(~np.asarray(flat))[0]:
        m = asked[:, a]
        values, counts = np.unique(f[m, a], return_counts=True)
        order = np.argsort(-counts, kind="stable")
        n_a = int(m.sum())
        outside_mode, outside_second = n_a - int(counts[order[0]]), n_a - int(counts[order[1]])
        if undrawn[:, a].max() >= outside_mode:
            off = w @ (m & (f[:, a] != values[order[0]])).astype(np.float64)
            out[:, a] = off == 0
        for b in np.where(undrawn[:, a] >= outside_second)[0]:
            out[b, a] = np.ptp(f[(w[b] > 0) & m, a]) == 0.0
    return out


def decompose(mf, my, vf, vy, cov, flat):
    """bias2, scale2, unexplained, r. For a constant prediction (``flat``) r is missing and unexplained is var y."""
    with np.errstate(divide="ignore", invalid="ignore"):
        bias2 = (mf - my) ** 2
        r = np.where(flat, np.nan, cov / np.sqrt(vf * vy))
        scale2 = np.where(flat, 0.0, vf - 2 * cov + np.where(flat, 0.0, cov * cov / vf))
        unexplained = np.where(flat, vy, vy - np.where(flat, 0.0, cov * cov / vf))
    return bias2, scale2, unexplained, r


def verdict(lo: float, hi: float) -> str:
    if hi < 0:
        return "beats its own constant"
    if lo > 0:
        return "worse than its own constant"
    return "undecided"


ARGMAX_MIN_VOTES = 10   # Revision 2, gap 4


def argmax_accuracy(f: np.ndarray, lab: Labels) -> dict[str, tuple]:
    """Per question, how often the largest prediction is the top vote, on galaxies with n >= 10.

    Returns (accuracy, galaxies, accuracy without tied votes, galaxies). Ties go to the first answer, as in
    ``top_answer_metrics`` of ``search/approaches.py``.
    """
    from vlm.data import QUESTION_SLICES

    out = {}
    for j, (q, sl) in enumerate(QUESTION_SLICES.items()):
        rows = (lab.votes[:, j] >= ARGMAX_MIN_VOTES) & lab.asked[:, sl].all(axis=1)
        if not rows.any():
            continue
        y = lab.y[rows][:, sl]
        top, true = f[rows][:, sl].argmax(axis=1), y.argmax(axis=1)
        hit = top == true
        untied = (y == y.max(axis=1, keepdims=True)).sum(axis=1) == 1
        out[q] = (float(hit.mean()), int(rows.sum()), float(hit[untied].mean()) if untied.any() else float("nan"),
                  int(untied.sum()))
    return out


def a2(split_sets, n_resamples: int = N_RESAMPLES) -> list[Path]:
    from vlm.data import FRACTION_COLUMNS, QUESTION_SLICES, train_answer_means
    from vlm.score import score

    from . import posttraining as pt

    qa = question_of_answer()
    qnames = list(QUESTION_SLICES)
    dec_rows, const_rows, sig_rows, parse_rows, cal_rows = [], [], [], [], []
    for split, sets, row_names in split_sets:
        lab = labels(split)
        N = len(lab.ids)
        w = draws(N, n_resamples)
        asked = lab.asked
        y0 = np.where(asked, lab.y, 0.0)
        est = floor_cells(lab)
        c1 = asked & (lab.n == 1)
        g = Sums(w)
        for a in range(30):
            g.add(("n", a), asked[:, a].astype(float))
            g.add(("y", a), y0[:, a])
            g.add(("yy", a), y0[:, a] ** 2)
        g.run()
        n_a = asked.sum(0).astype(float)
        N_all = n_a.sum()
        nb = np.stack([g(("n", a))[1] for a in range(30)], 1)            # (B, 30)
        undrawn = (w == 0).astype(np.float64) @ asked.astype(np.float64)    # (B, 30)
        syb = np.stack([g(("y", a))[1] for a in range(30)], 1)
        syyb = np.stack([g(("yy", a))[1] for a in range(30)], 1)
        f_lo_a = est.sum(0) / n_a
        se_c1 = {s.name: np.where(c1, (s.f - y0) ** 2, 0.0).sum(0) for s in sets}
        c1_a = c1.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            min_c1 = np.min(np.stack([se_c1[s.name] for s in sets]), 0) / c1_a
            who = [sets[int(i)].name if c1_a[a] else "" for a, i in
                   enumerate(np.argmin(np.stack([se_c1[s.name] for s in sets]), 0))]
        f_hi_a = f_lo_a + np.where(c1_a > 0, c1_a / n_a * np.nan_to_num(min_c1), 0.0)
        means = np.clip(train_answer_means().astype(np.float64), 0, 1)
        for s in sets:
            if s.name not in row_names:
                continue
            f = s.f
            base = dict(common(split, N), set=s.name, job=s.job, stage=s.stage, approach=s.approach, kind=s.kind)
            terms = {}
            for a in range(30):
                m = asked[:, a]
                fa, ya = f[m, a], lab.y[m, a]
                flat = bool(np.ptp(fa) == 0.0)
                mf, my = fa.mean(), ya.mean()
                vf, vy = ((fa - mf) ** 2).mean(), ((ya - my) ** 2).mean()
                cov = ((fa - mf) * (ya - my)).mean()
                b2, sc2, un, r = (float(x) for x in decompose(mf, my, vf, vy, cov, flat))
                mse = float(((fa - ya) ** 2).mean())
                close(b2 + sc2 + un, mse, f"{s.name} on {split}, {FRACTION_COLUMNS[a]}: decomposition")
                terms[a] = dict(mse=mse, bias2=b2, scale2=sc2, unexplained=un, r=r, flat=flat, sd_f=float(np.sqrt(vf)),
                                sd_y=float(np.sqrt(vy)), mean_f=float(mf), mean_y=float(my))
            total = sum(n_a[a] / N_all * terms[a]["mse"] for a in range(30))
            check_scorer(s, lab, total)
            # centred on the full-sample mean, so a constant set gives exact zeros
            sm = Sums(w)
            bins = np.clip(np.floor(f * 20 + 0.5), 0, 20).astype(int)
            # the mean of equal numbers can be off by one ulp
            mf0 = np.array([f[asked[:, a], a][0] if terms[a]["flat"] else terms[a]["mean_f"] for a in range(30)])
            cb0 = np.where(np.ptp(f, 0) == 0, f[0], f.mean(0))
            for a in range(30):
                m = asked[:, a]
                u = np.where(m, f[:, a] - mf0[a], 0.0)
                v = f[:, a] - cb0[a]
                sm.add(("u", a), u)
                sm.add(("uu", a), u * u)
                sm.add(("uy", a), u * y0[:, a])
                sm.add(("vall", a), v)
                sm.add(("vv", a), np.where(m, v * v, 0.0))
                sm.add(("vcy", a), np.where(m, v * (cb0[a] - y0[:, a]), 0.0))
                for b in range(N_CAL_BINS):
                    mb = m & (bins[:, a] == b)
                    if mb.any():
                        sm.add(("cn", a, b), mb.astype(float))
                        sm.add(("cf", a, b), np.where(mb, f[:, a], 0.0))
                        sm.add(("cy", a, b), np.where(mb, y0[:, a], 0.0))
            sm.run()
            sub = np.stack([sm(("u", a))[1] for a in range(30)], 1)
            suub = np.stack([sm(("uu", a))[1] for a in range(30)], 1)
            suyb = np.stack([sm(("uy", a))[1] for a in range(30)], 1)
            flat = np.array([terms[a]["flat"] for a in range(30)])
            mub, myb, vfb, vyb, covb = moments(sub, suub, suyb, syb, syyb, nb)
            mfb = mf0[None, :] + mub
            b2b, sc2b, unb, rb = decompose(mfb, myb, vfb, vyb, covb, flat[None, :])
            # r is undefined where the drawn cells are constant (A2 addendum)
            const_b = constant_in_resample(w, undrawn, f, asked, flat)
            wb = nb / nb.sum(1, keepdims=True)
            w_a = n_a / N_all
            # decomposition rows
            for scope, cols in [(FRACTION_COLUMNS[a], [a]) for a in range(30)] + \
                               [(q, list(range(30))[sl]) for q, sl in QUESTION_SLICES.items()] + [("all", list(range(30)))]:
                cols = np.array(cols)
                wa = n_a[cols] / n_a[cols].sum()
                wbb = nb[:, cols] / nb[:, cols].sum(1, keepdims=True)
                row = dict(base, level="answer" if len(cols) == 1 else ("all answers" if scope == "all" else "question"),
                           scope=scope, n_cells=int(n_a[cols].sum()))
                for name, pb in (("bias2", b2b), ("scale2", sc2b), ("unexplained", unb)):
                    with_ci(row, name, sum(wa[i] * terms[a][name] for i, a in enumerate(cols)), (wbb * pb[:, cols]).sum(1))
                mse = sum(wa[i] * terms[a]["mse"] for i, a in enumerate(cols))
                close(row["bias2"] + row["scale2"] + row["unexplained"], mse, f"{s.name} on {split}, {scope}: terms")
                row["mse"] = mse
                flo = float((wa * f_lo_a[cols]).sum())
                fhi = float((wa * f_hi_a[cols]).sum())
                row.update(F_lo=flo, F_hi=fhi, rest_F_lo=row["unexplained"] - flo, rest_F_hi=row["unexplained"] - fhi,
                           F_hi_set=who[cols[0]] if len(cols) == 1 else "per answer",
                           unexplained_below_F_lo="yes" if row["unexplained"] < flo else "")
                if len(cols) == 1:
                    t = terms[cols[0]]
                    row.update(r=t["r"] if not t["flat"] else "", sd_f=t["sd_f"], sd_y=t["sd_y"], mean_f=t["mean_f"],
                               mean_y=t["mean_y"], sd_f_zero="yes" if t["flat"] else "")
                row["note"] = ("population moments over the cells of each answer in C; groups are N_a-weighted sums; "
                               "F_hi per answer uses the lowest MSE of any set on that answer's n = 1 cells"
                               + subset_pass_note(split) + ensemble_cut_note(split, [who[a] for a in cols]))
                left_out = ~np.isfinite((wbb * sc2b[:, cols]).sum(1)) | ~np.isfinite((wbb * unb[:, cols]).sum(1))
                const_rows_b = const_b[:, cols].any(1)
                if (left_out & ~const_rows_b).any():
                    raise AssertionError(f"{s.name} on {split}, {scope}: a resampled term is not finite outside the "
                                         "resamples where an answer is constant")
                if const_rows_b.any():
                    which = [FRACTION_COLUMNS[a] for a in cols if const_b[:, a].any()]
                    row["note"] += (f"; in {int(const_rows_b.sum())} of {len(left_out)} resamples "
                                    + ("the answer is" if len(cols) == 1 else f"an answer ({', '.join(which)}) is")
                                    + " constant over the drawn galaxies, so r is undefined there (A2 addendum): "
                                    f"{int(left_out.sum())} of them are left out of the scale2 and unexplained "
                                    "intervals (their terms are not finite), the other "
                                    f"{int((const_rows_b & ~left_out).sum())} are kept with terms of rounding size; "
                                    "the values are unchanged")
                dec_rows.append(row)
            # own constant
            diff_a_p = np.array([terms[a]["sd_f"] * (terms[a]["sd_f"] - 2 * (0 if terms[a]["flat"] else terms[a]["r"])
                                                     * terms[a]["sd_y"]) for a in range(30)])
            for a in range(30):   # reading (a) is an identity
                m = asked[:, a]
                direct = terms[a]["mse"] - float(((f[m, a].mean() - lab.y[m, a]) ** 2).mean())
                close(diff_a_p[a] + 1.0, direct + 1.0, f"{s.name} on {split}, {FRACTION_COLUMNS[a]}: own constant (a)")
            diff_a_b = vfb - 2 * covb
            cb_p = cb0
            mse_cb_p = np.array([float(((cb_p[a] - lab.y[asked[:, a], a]) ** 2).mean()) for a in range(30)])
            diff_b_p = np.array([terms[a]["mse"] for a in range(30)]) - mse_cb_p
            # f = cb0 + v and c = cb0 + delta, delta = resampled mean of v
            delta = np.stack([sm(("vall", a))[1] for a in range(30)], 1) / N
            svvb = np.stack([sm(("vv", a))[1] for a in range(30)], 1)
            svcyb = np.stack([sm(("vcy", a))[1] for a in range(30)], 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                diff_b_b = (svvb + 2 * svcyb) / nb - delta ** 2 - 2 * delta * (cb0[None, :] - syb / nb)
            sv0 = np.array([sm(("vv", a))[0] + 2 * sm(("vcy", a))[0] for a in range(30)]) / n_a
            d0 = np.array([sm(("vall", a))[0] for a in range(30)]) / N
            for a in range(30):
                close(sv0[a] - d0[a] ** 2 - 2 * d0[a] * (cb0[a] - lab.y[asked[:, a], a].mean()) + 1.0, diff_b_p[a] + 1.0,
                      f"{s.name} on {split}, {FRACTION_COLUMNS[a]}: own constant (b) from sums")
            rmse_cb = float(np.sqrt((w_a * mse_cb_p).sum()))
            r_const = score(np.tile(cb_p, (N, 1)), lab.y32, lab.votes)["rmse"]
            close(rmse_cb, r_const, f"{s.name} on {split}: own constant (b) against vlm.checks' rule")
            raw_rows = np.round(f, 4)
            one_vector = len(np.unique(raw_rows, axis=0)) == 1
            rmse_s = float(np.sqrt(total))
            states = dict(one_answer_vector="yes" if one_vector else "",
                          within_margin_of_own_constant="yes" if abs(rmse_s - rmse_cb) <= CONSTANT_WITHIN else "",
                          unreadable="yes" if s.n_missing / f.size > 0.5 else "",
                          share_values_unparsed=s.n_missing / f.size)
            for reading, dp, db, note in (("a", diff_a_p, diff_a_b, "constant = mean of f over the cells of the answer in C; "
                                           "MSE - MSE_constant = sd f (sd f - 2 r sd y) exactly"),
                                          ("b", diff_b_p, diff_b_b, "constant = mean of f over every galaxy of the split, "
                                           "asked or not (vlm/checks.py rmse_constant); the identity is not exact: the "
                                           "difference is computed directly")):
                for a in range(30):
                    t = terms[a]
                    row = dict(base, reading=reading, level="answer", scope=FRACTION_COLUMNS[a], n_cells=int(n_a[a]),
                               r=t["r"] if not t["flat"] else "", sd_f=t["sd_f"], sd_y=t["sd_y"],
                               threshold=t["sd_f"] / (2 * t["sd_y"]) if t["sd_y"] else "", note=note)
                    with_ci(row, "mse_minus_mse_own_constant", dp[a], db[:, a])
                    row["verdict"] = verdict(row["mse_minus_mse_own_constant_lo"], row["mse_minus_mse_own_constant_hi"])
                    const_rows.append(row)
                row = dict(base, reading=reading, level="all answers", scope="all", n_cells=int(N_all), note=note,
                           rmse=rmse_s, rmse_own_constant=rmse_cb if reading == "b" else
                           float(np.sqrt(total - (w_a * dp).sum())), **states)
                with_ci(row, "mse_minus_mse_own_constant", (w_a * dp).sum(), (wb * db).sum(1))
                row["verdict"] = verdict(row["mse_minus_mse_own_constant_lo"], row["mse_minus_mse_own_constant_hi"])
                const_rows.append(row)
            # signal
            r_p = np.array([np.nan if terms[a]["flat"] else terms[a]["r"] for a in range(30)])
            ok = np.isfinite(r_p)
            row = dict(base, n_cells=int(N_all), share_weight_r_missing=float(w_a[~ok].sum()),
                       is_text_route="yes" if s.stage in TEXT_STAGES else "", rmse=rmse_s)
            if ok.any():
                with_ci(row, "mean_r", (w_a[ok] * r_p[ok]).sum() / w_a[ok].sum(),
                        np.nansum(wb[:, ok] * rb[:, ok], 1) / wb[:, ok].sum(1))
            undefined = const_b | flat[None, :]
            if not np.isfinite(rb[~undefined]).all():
                raise AssertionError(f"{s.name} on {split}: a resampled r is not finite outside the resamples "
                                     "where the answer is constant")
            any_b = const_b.any(1)
            row["n_resamples_answer_constant"] = int(any_b.sum())
            r0 = np.where(undefined, 0.0, rb)
            if ok.any():
                if any_b.any():
                    okb = ok[None, :] & ~undefined
                    mr_b = np.where(okb, wb * r0, 0.0).sum(1) / np.where(okb, wb, 0.0).sum(1)
                    mr_b = np.where(any_b, mr_b, np.nansum(wb[:, ok] * rb[:, ok], 1) / wb[:, ok].sum(1))
                    row["mean_r_lo"], row["mean_r_hi"] = ci(mr_b)
                lo0, hi0 = ci(np.nansum(wb[:, ok] * r0[:, ok], 1) / wb[:, ok].sum(1))
                row["mean_r_lo_counted_as_0"], row["mean_r_hi_counted_as_0"] = lo0, hi0
            m0_b = np.nansum(wb * r0, 1)
            with_ci(row, "mean_r_missing_as_0", np.nansum(w_a * np.where(ok, r_p, 0.0)), m0_b)
            (row["mean_r_missing_as_0_lo_resamples_left_out"],
             row["mean_r_missing_as_0_hi_resamples_left_out"]) = ci(m0_b[~any_b])
            fits = []
            if s.job != "ensemble" and (s.job, s.stage) != MEAN_PREDICTOR:
                have = {sp for sp in ("val", "val_pool") if predictions.have(s.job, s.stage, sp)}
                if "val_pool" in have:
                    pool = pt._val(s.job, s.stage, "val_pool")
                    fits.append(("pool", pool, *pt.labels("val_pool")))
                    fits.append(("300", pt.first_300(pool), *pt.labels("val")))
                elif "val" in have:
                    fits.append(("300", pt._val(s.job, s.stage, "val"), *pt.labels("val")))
            for which, vp, vt, vv in fits:
                lines = pt.fit_lines(vp, vt, vv)
                row[f"rmse_recalibrated_{which}"] = score(pt.apply_lines(f, lines), lab.y32, lab.votes)["rmse"]
                row[f"recalibration_galaxies_{which}"] = len(vp)
            row["note"] = ("mean_r: N_a/N-weighted mean of the per-answer correlation over the answers where sd f > 0 "
                           "(weights renormalised); mean_r_missing_as_0: those answers counted with r = 0; recalibration: "
                           "search/posttraining.py's rule (per answer least squares on the set's own validation "
                           "predictions, applied to test, clipped to [0, 1])"
                           + ("" if fits else "; no validation predictions: no recalibration"))
            if any_b.any():
                row["note"] += (f"; in {int(any_b.sum())} of {len(any_b)} resamples an answer is constant over the "
                                "drawn galaxies, so its r is undefined there (A2 addendum): mean_r_lo/hi leave it out "
                                "of those resamples (weights renormalised), mean_r_*_counted_as_0 count it r = 0; "
                                "mean_r_missing_as_0_lo/hi count it r = 0, mean_r_missing_as_0_*_resamples_left_out "
                                "leave those resamples out")
            sig_rows.append(row)
            # parsing
            if s.stage in TEXT_STAGES:
                acc, acc_mean = argmax_accuracy(f, lab), argmax_accuracy(np.tile(means, (N, 1)), lab)
                for q, (a1_, n1_, a2_, n2_) in acc.items():
                    parse_rows.append(dict(base, level="question", question=q, argmax_accuracy=a1_,
                                           argmax_galaxies=n1_, argmax_accuracy_ties_left_out=a2_,
                                           argmax_galaxies_ties_left_out=n2_,
                                           mean_predictor_argmax_accuracy=acc_mean[q][0],
                                           mean_predictor_argmax_accuracy_ties_left_out=acc_mean[q][2],
                                           note=ARGMAX_NOTE))
                parsed = asked & s.finite
                sq = (f - y0) ** 2
                tm = np.where(s.finite, f, means[None, :])
                parse_rows.append(dict(base, share_values_unparsed=s.n_missing / f.size,
                                       share_cells_unparsed=float((asked & ~s.finite).sum() / N_all),
                                       n_cells_parsed=int(parsed.sum()),
                                       rmse_parsed_cells_only=float(np.sqrt(sq[parsed].mean())) if parsed.any() else "",
                                       rmse_as_scored=rmse_s,
                                       rmse_unparsed_as_training_mean=score(tm, lab.y32, lab.votes)["rmse"],
                                       parsing_rule=PARSE_RULE, fill_rule=FILL_RULE, level="all", question="all",
                                       argmax_accuracy=float(np.mean([v[0] for v in acc.values()])),
                                       argmax_accuracy_ties_left_out=float(np.nanmean([v[2] for v in acc.values()])),
                                       mean_predictor_argmax_accuracy=float(np.mean([v[0] for v in acc_mean.values()])),
                                       mean_predictor_argmax_accuracy_ties_left_out=float(
                                           np.nanmean([v[2] for v in acc_mean.values()])),
                                       note="values: all 30 per galaxy; cells: the cells of C; argmax columns: the "
                                            "plain mean over questions (Revision 2)"))
            # calibration
            for scope, cols in [(q, list(range(30))[sl]) for q, sl in QUESTION_SLICES.items()] + [("all", list(range(30)))]:
                rel_p = ece_p = 0.0
                rel_b = np.zeros(n_resamples)
                ece_b = np.zeros(n_resamples)
                n_scope, n_scope_b = n_a[cols].sum(), nb[:, cols].sum(1)
                pooled = {}
                for a in cols:
                    for b in range(N_CAL_BINS):
                        if ("cn", a, b) not in sm.keys:
                            continue
                        cn, cnb = sm(("cn", a, b))
                        cf, cfb = sm(("cf", a, b))
                        cy, cyb = sm(("cy", a, b))
                        d = cf / cn - cy / cn
                        rel_p += cn / n_scope * d * d
                        ece_p += cn / n_scope * abs(d)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            db_ = np.where(cnb > 0, (cfb - cyb) / cnb, 0.0)
                        rel_b += cnb / n_scope_b * db_ * db_
                        ece_b += cnb / n_scope_b * np.abs(db_)
                        p0 = pooled.setdefault(b, [0.0, 0.0, 0.0])
                        p0[0] += cn; p0[1] += cf; p0[2] += cy
                        if scope == "all":
                            cal_rows.append(dict(base, level="answer x bin", scope=FRACTION_COLUMNS[a], bin_centre=b / 20,
                                                 n_cells=int(cn), mean_prediction=cf / cn, mean_label=cy / cn))
                for b in sorted(pooled):
                    cn, cf, cy = pooled[b]
                    cal_rows.append(dict(base, level="pooled bin", scope=scope, bin_centre=b / 20, n_cells=int(cn),
                                         mean_prediction=cf / cn, mean_label=cy / cn))
                row = dict(base, level="reliability", scope=scope, n_cells=int(n_scope),
                           note="REL = sum over answers and bins of (N_ab/N)(mean f_ab - mean y_ab)^2 in MSE units; "
                                "ECE the same with |.|; bins [(k-0.5)/20, (k+0.5)/20), an edge goes to the upper bin; every term is a "
                                "square (or |.|) of a noisy bin mean, so REL and ECE are biased upward and the "
                                "resamples add the same noise again: for a well-calibrated set the percentile interval "
                                "can lie above the full-sample value (compare REL_resample_mean)")
                with_ci(row, "REL", rel_p, rel_b)
                with_ci(row, "ECE", ece_p, ece_b)
                row["REL_resample_mean"], row["ECE_resample_mean"] = float(rel_b.mean()), float(ece_b.mean())
                cal_rows.append(row)
            del sm
    dec_cols = ["set", "job", "stage", "approach", "kind", "split", "n_galaxies", "level", "scope", "n_cells", "mse",
                "bias2", "bias2_lo", "bias2_hi", "scale2", "scale2_lo", "scale2_hi", "unexplained", "unexplained_lo",
                "unexplained_hi", "F_lo", "F_hi", "F_hi_set", "rest_F_lo", "rest_F_hi", "unexplained_below_F_lo", "r",
                "sd_f", "sd_y", "mean_f", "mean_y", "sd_f_zero", "note", "decided_after_test_scores_seen", "protocol"]
    const_cols = ["set", "job", "stage", "approach", "kind", "split", "n_galaxies", "reading", "level", "scope", "n_cells",
                  "r", "sd_f", "sd_y", "threshold", "mse_minus_mse_own_constant", "mse_minus_mse_own_constant_lo",
                  "mse_minus_mse_own_constant_hi", "verdict", "rmse", "rmse_own_constant", "one_answer_vector",
                  "within_margin_of_own_constant", "unreadable", "share_values_unparsed", "note",
                  "decided_after_test_scores_seen", "protocol"]
    sig_cols = ["set", "job", "stage", "approach", "kind", "split", "n_galaxies", "is_text_route", "n_cells", "rmse",
                "mean_r", "mean_r_lo", "mean_r_hi", "mean_r_missing_as_0", "mean_r_missing_as_0_lo",
                "mean_r_missing_as_0_hi", "mean_r_missing_as_0_lo_resamples_left_out",
                "mean_r_missing_as_0_hi_resamples_left_out", "mean_r_lo_counted_as_0", "mean_r_hi_counted_as_0",
                "n_resamples_answer_constant", "share_weight_r_missing", "rmse_recalibrated_pool",
                "recalibration_galaxies_pool", "rmse_recalibrated_300", "recalibration_galaxies_300", "note",
                "decided_after_test_scores_seen", "protocol"]
    parse_cols = ["set", "job", "stage", "approach", "kind", "split", "n_galaxies", "level", "question",
                  "share_values_unparsed", "share_cells_unparsed", "n_cells_parsed", "rmse_parsed_cells_only",
                  "rmse_as_scored", "rmse_unparsed_as_training_mean", "argmax_accuracy", "argmax_galaxies",
                  "argmax_accuracy_ties_left_out", "argmax_galaxies_ties_left_out", "mean_predictor_argmax_accuracy",
                  "mean_predictor_argmax_accuracy_ties_left_out", "parsing_rule", "fill_rule", "note",
                  "decided_after_test_scores_seen", "protocol"]
    cal_cols = ["set", "job", "stage", "approach", "kind", "split", "n_galaxies", "level", "scope", "bin_centre", "n_cells",
                "mean_prediction", "mean_label", "REL", "REL_lo", "REL_hi", "REL_resample_mean", "ECE", "ECE_lo", "ECE_hi",
                "ECE_resample_mean", "note",
                "decided_after_test_scores_seen", "protocol"]
    return [write_csv("error_decomposition.csv", dec_cols, dec_rows), write_csv("own_constant_test.csv", const_cols, const_rows),
            write_csv("prompt_signal.csv", sig_cols, sig_rows), write_csv("parsing.csv", parse_cols, parse_rows),
            write_csv("calibration.csv", cal_cols, cal_rows)]


# A3: shared mistakes without the shared label noise

def same_recipe(a: str, b: str) -> bool:
    def strip(name):
        return name.replace("_seed1_kept", "_kept").replace("_seed1_last", "_last")
    return a != b and strip(a) == strip(b) and ("_seed1_" in a) != ("_seed1_" in b)


def floor_resamples(lab: Labels, sets: list[Set], w: np.ndarray, mask: np.ndarray):
    """F_lo and F_hi on the cells ``mask``, and the set with the lowest MSE on the n = 1 cells.

    F_hi is resampled twice, with the minimum taken per resample and with the set fixed.
    """
    est = floor_cells(lab)
    c1 = mask & (lab.n == 1)
    sm = Sums(w)
    sm.add("cnt", mask.sum(1))
    sm.add("cnt1", c1.sum(1))
    sm.add("flo", (est * mask).sum(1))
    for s in sets:
        sm.add(("c1", s.name), np.where(c1, (s.f - np.where(lab.asked, lab.y, 0.0)) ** 2, 0.0).sum(1))
    sm.run()
    cnt, cntb = sm("cnt")
    flo, flob = sm("flo")
    lo_p, lo_b = flo / cnt, ratio(flob, cntb)
    n1, n1b = sm("cnt1")
    if not n1:
        return lo_p, lo_b, lo_p, lo_b, lo_b, ""
    pts = np.array([sm(("c1", s.name))[0] for s in sets]) / n1
    bts = ratio(np.stack([sm(("c1", s.name))[1] for s in sets], 1), n1b[:, None])
    k = int(np.argmin(pts))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mins = np.nanmin(bts, 1)
    share, shareb = n1 / cnt, ratio(n1b, cntb)
    return lo_p, lo_b, lo_p + share * pts[k], lo_b + shareb * mins, lo_b + shareb * bts[:, k], sets[k].name


def a3(split_sets, n_resamples: int = N_RESAMPLES) -> list[Path]:
    pair_rows, ens_rows = [], []
    recorded = {r["variant"]: r for r in read_csv(TABLES / "posttraining.csv") if r.get("step") == "ensemble"}
    for split, sets, row_names in split_sets:
        lab = labels(split)
        N = len(lab.ids)
        w = draws(N, n_resamples)
        y0 = np.where(lab.asked, lab.y, 0.0)
        c10 = lab.asked & (lab.n >= 10)
        n_c, n_c10 = float(lab.asked.sum()), float(c10.sum())
        by_name = {s.name: s for s in sets}
        F = floor_resamples(lab, sets, w, lab.asked)
        F10 = floor_resamples(lab, sets, w, c10)
        base = dict(common(split, N), floor=FLOOR_NAME)
        if split == "test":
            members = [s for s in sets if s.name in row_names]
            res = {s.name: np.where(lab.asked, s.f - y0, 0.0) for s in members}
            names = sorted(res)
            sm = Sums(w)
            pairs = [(a, b) for i, a in enumerate(names) for b in names[i:]]
            for a, b in pairs:
                prod = res[a] * res[b]
                sm.add((a, b, "C"), prod.sum(1))
                sm.add((a, b, "C10"), (prod * c10).sum(1))
            sm.run()
            counts = {"C": (n_c, w @ lab.asked.sum(1).astype(float)), "C10": (n_c10, w @ c10.sum(1).astype(float))}
            S = {}
            for a, b in pairs:
                for which, (n, nb_) in counts.items():
                    p, bb = sm((a, b, which))
                    S[(a, b, which)] = S[(b, a, which)] = (p / n, ratio(bb, nb_))
            for a, b in pairs:
                if a == b:
                    continue
                row = dict(base, set_a=a, set_b=b, n_cells=int(n_c),
                           pair="same recipe, different seed" if same_recipe(a, b) else "")
                for which, (lo_p, lo_b, hi_p, hi_a, hi_b, hi_set) in (("C", F), ("C10", F10)):
                    sab, sabb = S[(a, b, which)]
                    saa, saab = S[(a, a, which)]
                    sbb, sbbb = S[(b, b, which)]
                    sfx = "" if which == "C" else "_C10"
                    with_ci(row, "corr_raw" + sfx, sab / np.sqrt(saa * sbb), sabb / np.sqrt(saab * sbbb))
                    for fname, fp, fb, fb2 in (("F_lo", lo_p, lo_b, None), ("F_hi", hi_p, hi_a, hi_b)):
                        if which == "C10" and fname == "F_hi":
                            continue
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ok = saa - fp > 0 and sbb - fp > 0
                            pt_ = (sab - fp) / np.sqrt((saa - fp) * (sbb - fp)) if ok else np.nan
                            bt = (sabb - fb) / np.sqrt((saab - fb) * (sbbb - fb))
                        col = "rho_star_" + fname + sfx
                        if ok:
                            with_ci(row, col, pt_, bt)
                            if fb2 is not None:
                                with np.errstate(divide="ignore", invalid="ignore"):
                                    bt2 = (sabb - fb2) / np.sqrt((saab - fb2) * (sbbb - fb2))
                                row[col + "_fixed_set_lo"], row[col + "_fixed_set_hi"] = ci(bt2)
                        else:
                            row[col] = ""
                    row["F_lo" + sfx], row["F_hi" + sfx] = float(lo_p), float(hi_p)
                    row["S_ab" + sfx], row["S_aa" + sfx], row["S_bb" + sfx] = float(sab), float(saa), float(sbb)
                row["note"] = ("S = mean over the cells of e_a e_b (uncentred); rho* = (S_ab - F)/sqrt((S_aa - F)(S_bb - F)), "
                               "missing where S_aa - F or S_bb - F is not above 0; C10: cells with n >= 10, where "
                               "F_hi = F_lo; *_fixed_set: F_hi with the set fixed to the full-sample minimiser")
                pair_rows.append(row)
            del sm, res
        for name, ms in sorted(ensemble_members().items()):
            if not all(f"{j}/{st}" in by_name for j, st in ms):
                continue
            if split == "test":
                fs = [by_name[f"{j}/{st}"].f for j, st in ms]
            else:   # own subset files, as in search/posttraining.py. A text model's subset pass
                # differs from its full-test values
                if not all(predictions.have(j, st, split) for j, st in ms):
                    continue
                fs = [filled(predictions.load(j, st, split))[0] for j, st in ms]
            M = len(fs)
            mean = np.mean(fs, axis=0)
            e = [np.where(lab.asked, f - y0, 0.0) for f in fs]
            mse_avg = float((np.where(lab.asked, mean - y0, 0.0) ** 2).sum() / n_c)
            ens = by_name.get(f"ensemble/{name}") if split == "test" else None
            if ens is not None:
                close(mse_avg, float(squared_errors(ens, lab).sum() / n_c), f"{name} on {split}: ensemble from members")
            rec = recorded.get(name, {}).get("test_rmse_after" if split == "test" else "test_subset_rmse_after")
            if rec:
                close(mse_avg, float(rec) ** 2, f"{name} on {split}: against posttraining.csv")
            Smat = np.array([[float((ea * eb).sum() / n_c) for eb in e] for ea in e])
            mse_m = np.diag(Smat)
            diversity = float(np.mean([(np.where(lab.asked, f - mean, 0.0) ** 2).sum() / n_c for f in fs]))
            close(float(mse_m.mean() - diversity), mse_avg, f"{name} on {split}: ambiguity decomposition")
            lo_p, _, hi_p, _, _, _ = F
            for fname, fp in (("F_lo", lo_p), ("F_hi", hi_p)):
                identity = fp + (Smat - fp).sum() / M ** 2
                close(identity, mse_avg, f"{name} on {split}: identity at {fname}")
            row = dict(base, ensemble=name, members="; ".join(f"{j}/{st}" for j, st in ms), n_members=M,
                       member_files="full-test files" if split == "test" else "the members' own test-subset files",
                       mse_ensemble=mse_avg, rmse_ensemble=float(np.sqrt(mse_avg)),
                       rmse_recorded=float(rec) if rec else "", mean_member_mse=float(mse_m.mean()),
                       best_member_mse=float(mse_m.min()),
                       best_member=f"{ms[int(np.argmin(mse_m))][0]}/{ms[int(np.argmin(mse_m))][1]}",
                       diversity=diversity, F_lo=float(lo_p), F_hi=float(hi_p),
                       mean_cross_term_minus_F_lo=float((Smat - lo_p)[~np.eye(M, dtype=bool)].mean()) if M > 1 else "",
                       mean_cross_term_minus_F_hi=float((Smat - hi_p)[~np.eye(M, dtype=bool)].mean()) if M > 1 else "",
                       idealised_mse_F_lo=float(lo_p + (mse_m - lo_p).mean() / M),
                       idealised_mse_F_hi=float(hi_p + (mse_m - hi_p).mean() / M),
                       ensemble_beats_best_member="yes" if mse_avg < mse_m.min() else "no",
                       note="MSE_avg = F + (1/M^2) sum (S_mm' - F), checked at F_lo and F_hi; MSE_avg = mean member MSE - "
                            "diversity (ambiguity decomposition), checked; idealised: F + mean_m (S_mm - F)/M, if the "
                            "members' errors against the true fraction were unrelated; averaging guarantees only "
                            "MSE_avg <= mean member MSE, which is why an ensemble can lose to its best member"
                            + subset_pass_note(split) + ensemble_cut_note(split, [f"ensemble/{name}"]))
            row["idealised_rmse_F_lo"], row["idealised_rmse_F_hi"] = (float(np.sqrt(row["idealised_mse_F_lo"])),
                                                                      float(np.sqrt(row["idealised_mse_F_hi"])))
            ens_rows.append(row)
    pair_cols = ["split", "n_galaxies", "floor", "set_a", "set_b", "pair", "n_cells", "S_ab", "S_aa", "S_bb", "F_lo", "F_hi",
                 "corr_raw", "corr_raw_lo", "corr_raw_hi", "rho_star_F_lo", "rho_star_F_lo_lo", "rho_star_F_lo_hi",
                 "rho_star_F_hi", "rho_star_F_hi_lo", "rho_star_F_hi_hi", "rho_star_F_hi_fixed_set_lo",
                 "rho_star_F_hi_fixed_set_hi", "S_ab_C10", "S_aa_C10", "S_bb_C10", "F_lo_C10", "F_hi_C10", "corr_raw_C10",
                 "corr_raw_C10_lo", "corr_raw_C10_hi", "rho_star_F_lo_C10", "rho_star_F_lo_C10_lo", "rho_star_F_lo_C10_hi",
                 "note", "decided_after_test_scores_seen", "protocol"]
    ens_cols = ["split", "n_galaxies", "floor", "ensemble", "members", "n_members", "member_files", "mse_ensemble", "rmse_ensemble",
                "rmse_recorded", "mean_member_mse", "best_member_mse", "best_member", "ensemble_beats_best_member",
                "diversity", "F_lo", "F_hi", "mean_cross_term_minus_F_lo", "mean_cross_term_minus_F_hi",
                "idealised_mse_F_lo", "idealised_rmse_F_lo", "idealised_mse_F_hi", "idealised_rmse_F_hi", "note",
                "decided_after_test_scores_seen", "protocol"]
    return [write_csv("residual_correlation.csv", pair_cols, pair_rows), write_csv("ensemble_algebra.csv", ens_cols, ens_rows)]


# A4: winner's curse on the 300 selection galaxies

FIRST, SECOND = slice(0, 300), slice(300, 600)   # in the order of val_ids.txt


def pool_kind(job: str, stage: str) -> tuple[str, str, bool]:
    """(kind of run, galaxies its decisions read, whether the other 1,700 are among them)"""
    if stage == "p":
        return ("winner of the search over programs (variant A)",
                "the 300: the winner is the scored candidate with the lowest RMSE on the 300", False)
    if stage == "p_superseded":
        return ("winner of the search over programs before the search was reopened (variant A)",
                "the 300: the winner of the rounds before reopening, by RMSE on the 300", False)
    if stage == "t":
        return ("final of the config-and-program search (variant B)",
                "the 300 chose config and program; the second 300 (ids 301-600, part of the 1,700) chose the kept "
                "reading and the program before or after GEPA", True)
    if stage.endswith("_kept") or stage.endswith("_kept_tta"):
        return ("kept weights of a later 2-hour run", "the whole pool: the kept reading is the lowest RMSE on the "
                "2,000 (the 1,700 included)", True)
    if job.endswith("-dspy"):
        return ("last weights of a run of the search with the optimised proposer (variant C)",
                "the 300 chose the config; the proposer's optimisation scored its calls on the 1,700", True)
    if stage.endswith("_last"):
        return ("last weights of a later 2-hour run", "the 300: the search chose the config on the 300; the last "
                "weights are taken without a choice (the pool readings chose nothing for them)", False)
    return ("other", "not determined from the records", True)


def a4(_=None, n_resamples: int = N_RESAMPLES) -> list[Path]:
    from . import posttraining as pt

    ids = predictions.ids("val_pool")
    first = predictions.ids("val")
    if list(ids[:300]) != list(first):
        raise AssertionError("the 300 are not the first 300 of the validation pool")
    targets, votes = pt.labels("val_pool")
    asked = pt.counted(targets, votes)
    y0 = np.where(asked, targets.astype(np.float64), 0.0)
    cells = asked.sum(1).astype(float)
    rng = np.random.default_rng(SEED)
    strata = {"first_300": np.arange(0, 300), "second_300": np.arange(300, 600), "rest_1400": np.arange(600, 2000)}
    w = {k: np.zeros((n_resamples, 2000)) for k in strata}
    for b in range(n_resamples):   # stratified
        for k, idx in strata.items():
            w[k][b] += np.bincount(idx[rng.integers(0, len(idx), len(idx))], minlength=2000)
    w["other_1700"] = w["second_300"] + w["rest_1400"]
    groups = {"first_300": np.arange(0, 300), "other_1700": np.arange(300, 2000),
              "second_300": np.arange(300, 600), "rest_1400": np.arange(600, 2000)}
    winners = {(r["job"], r["variant"]): r for r in read_csv(TABLES / "program_search_winners.csv")}
    rows, rep = [], []
    base = {"decided_after_test_scores_seen": "yes", "protocol": PROTOCOL, "n_resamples": n_resamples, "seed": SEED}
    entries = sorted({(r["job"], r["stage"]) for r in predictions.manifest() if r["split"] == "val_pool" and r["job"]})
    for job, stage in entries:
        kind, read, read_1700 = pool_kind(job, stage)
        row = dict(base, job=job, stage=stage, kind=kind, galaxies_its_decisions_read=read)
        f = pt._val(job, stage, "val_pool")
        se = np.where(asked, (f - y0) ** 2, 0.0).sum(1)
        point = {g: float(np.sqrt(se[i].sum() / cells[i].sum())) for g, i in groups.items()}
        boot = {g: np.sqrt(ratio(w[g] @ se, w[g] @ cells)) for g in groups}
        for g in groups:
            row[f"n_galaxies_{g}"] = len(groups[g])
        if read_1700 and stage != "t":
            row["note"] = "the 1,700 were also read by a decision of this run: no difference reported"
            rows.append(row)
            continue
        for g in ("first_300", "other_1700") + (("second_300", "rest_1400") if stage == "t" else ()):
            with_ci(row, f"rmse_{g}", point[g], boot[g])
        if stage == "t":
            for a, b in (("first_300", "rest_1400"), ("second_300", "rest_1400")):
                d = boot[a] - boot[b]
                with_ci(row, f"diff_{a}_minus_{b}", point[a] - point[b], d)
                row[f"share_{a}_below_{b}"] = float(np.mean(d < 0))
            row["note"] = ("the second 300 lie in the 1,700 and chose the reading and the program, so the 300 are "
                           "compared with the untouched 1,400 (ids 601-2000) instead of the 1,700")
        else:
            d = boot["first_300"] - boot["other_1700"]
            with_ci(row, "diff_first_300_minus_other_1700", point["first_300"] - point["other_1700"], d)
            row["share_first_300_below_other_1700"] = float(np.mean(d < 0))
            row["note"] = "RMSE of the pool pass (scored once after the search) on each group"
            if stage.endswith("_last"):
                row["note"] += ("; per weights, not per run (Revision 2, second reading): under the main reading there "
                                "is no row, because the run's kept reading read all 2,000")
        if stage in ("p", "p_superseded") and (job, "A") in winners:
            wr = winners[(job, "A")]
            key = "winner_val_rmse" if stage == "p" else "winner_before_reopening_val_rmse"
            if wr.get(key):
                row["rmse_first_300_selection_pass"] = float(wr[key])
                rep.append(dict(base, job=job, program=f"{stage}: the winning program of variant A", galaxies="the 300",
                                pass_a="the search's scoring of the winner", rmse_a=float(wr[key]),
                                pass_b="the pool pass after the search, on its first 300 rows", rmse_b=point["first_300"],
                                difference=point["first_300"] - float(wr[key]),
                                note="same file, same model, same galaxies, scored twice"))
        rows.append(row)
    # the starting programs have no pool predictions
    for (job, variant), wr in sorted(winners.items()):
        rows.append(dict(base, job=job, stage="given", kind=f"given first candidate of variant {variant}",
                         galaxies_its_decisions_read="none (it is the starting point)",
                         note="no predictions of the given program on the validation pool are stored: no row of numbers"))
        # variant A starts from the DSPy prompt of stage d
        if variant == "A" and wr.get("given_val_rmse"):
            d_rows = [r for r in read_csv(TABLES / "approaches.csv") if r["job"] == job and r["stage"] == "d"
                      and r["validation_set"].startswith("the first 300") and r["val_rmse"]]
            if d_rows:
                rep.append(dict(base, job=job, program="the DSPy prompt of stage d", galaxies="the 300",
                                pass_a="stage d as scored by the prompt harness", rmse_a=float(d_rows[0]["val_rmse"]),
                                pass_b="the same prompt as the given single-call program of variant A",
                                rmse_b=float(wr["given_val_rmse"]),
                                difference=float(wr["given_val_rmse"]) - float(d_rows[0]["val_rmse"]),
                                note="the same prompt in two harnesses (the protocol: 'it then measures how far the same "
                                     "prompt scores apart in the two harnesses')"))
            if wr.get("winner_program_same_as_given") == "true":
                rep.append(dict(base, job=job, program="the given program, which is also the winner", galaxies="the 300",
                                pass_a="its first scoring as the given candidate", rmse_a=float(wr["given_val_rmse"]),
                                pass_b="its scoring as the winner", rmse_b=float(wr["winner_val_rmse"]),
                                difference=float(wr["winner_val_rmse"]) - float(wr["given_val_rmse"]),
                                note="identical file, two scoring runs on the same galaxies"))
    # variant B: GEPA changed nothing, so one program was scored twice
    import json

    for f in job_folders.glob(RESULTS, "*/text_search/gepa/result.json"):
        g = json.loads(f.read_text())
        job = f.parent.parent.parent.name
        if g.get("no_instruction_changed") and g.get("same_galaxies") and g.get("after_rmse_second_300") is not None:
            rep.append(dict(base, job=job, program="the variant B program on the kept adapter, before and after a GEPA "
                            "that changed no instruction", galaxies="the second 300",
                            pass_a="scored before GEPA", rmse_a=float(g["before_rmse_second_300"]),
                            pass_b="scored after GEPA", rmse_b=float(g["after_rmse_second_300"]),
                            difference=float(g["after_rmse_second_300"]) - float(g["before_rmse_second_300"]),
                            note="same adapter, same instructions, same galaxies" + (
                                "; the two numbers are identical to the last digit: the record does not show whether "
                                "the second pass reused the first" if g["after_rmse_second_300"] ==
                                g["before_rmse_second_300"] else "")))
    cols = ["job", "stage", "kind", "galaxies_its_decisions_read", "n_galaxies_first_300", "n_galaxies_other_1700",
            "n_galaxies_second_300", "n_galaxies_rest_1400", "rmse_first_300_selection_pass", "rmse_first_300",
            "rmse_first_300_lo", "rmse_first_300_hi", "rmse_other_1700", "rmse_other_1700_lo", "rmse_other_1700_hi",
            "diff_first_300_minus_other_1700", "diff_first_300_minus_other_1700_lo", "diff_first_300_minus_other_1700_hi",
            "share_first_300_below_other_1700", "rmse_second_300", "rmse_second_300_lo", "rmse_second_300_hi",
            "rmse_rest_1400", "rmse_rest_1400_lo", "rmse_rest_1400_hi", "diff_first_300_minus_rest_1400",
            "diff_first_300_minus_rest_1400_lo", "diff_first_300_minus_rest_1400_hi", "share_first_300_below_rest_1400",
            "diff_second_300_minus_rest_1400", "diff_second_300_minus_rest_1400_lo", "diff_second_300_minus_rest_1400_hi",
            "share_second_300_below_rest_1400", "note", "n_resamples", "seed", "decided_after_test_scores_seen", "protocol"]
    rep_cols = ["job", "program", "galaxies", "pass_a", "rmse_a", "pass_b", "rmse_b", "difference", "note",
                "decided_after_test_scores_seen", "protocol"]
    for r in rep:
        r.pop("n_resamples", None), r.pop("seed", None)
    return [write_csv("winners_curse.csv", cols, rows), write_csv("scoring_repeatability.csv", rep_cols, rep)]


# A5: leakage check for the more-data runs

A5_RADII = (3.0, 60.0)
MORE_DATA_RUNS = ("moredata_all", "moredata_all_seed1", "moredata_desi")


class LeakageFound(AssertionError):
    """Training rows too close to a held-out Galaxy Zoo 2 galaxy."""


def manifest_splits(rows: dict) -> tuple[list[str], list[str]]:
    """Split and note of every catalogue row, from ``extra/splits``."""
    from extra import manifest

    where = {k: n for n, k in enumerate(rows["key"])}
    split, note = ["train"] * len(where), [""] * len(where)
    for name in manifest.LISTED:
        for key, why in manifest.listed(name).items():
            if key not in where:
                raise AssertionError(f"{key} is in {name}.txt but in no file on this disk")
            split[where[key]], note[where[key]] = name, why
    for n, (g, sp) in enumerate(zip(rows["gz2"], split)):
        if not note[n]:
            note[n] = "gz2_train" if g else "published train split"
    return split, note


def runs_read_the_manifest(recorded: dict) -> list[dict]:
    """Compares the training data in each more-data run's record with the manifest."""
    out = []
    for f in job_folders.glob(RESULTS, "*/shared_loader/*/record.json"):
        if f.parent.name not in MORE_DATA_RUNS:
            continue
        import json

        r = json.loads(f.read_text())["train_data"]
        want = {k: v for k, v in recorded["counts"]["train_rows_per_set"].items() if k in r["rows_per_set"]}
        out.append({"run": f"{f.parent.parent.parent.name}/{f.parent.name}", "treatment": r["treatment"],
                    "fingerprint_matches": r.get("manifest", {}).get("fingerprint") == recorded["fingerprints"]["all"],
                    "rows_match": r["rows_per_set"] == want, "rows_per_set": r["rows_per_set"]})
    return out


def a5(_=None) -> list[Path]:
    from collections import Counter

    from extra import coords, crossmatch, manifest

    rows, _pins = manifest.catalogue()
    rows = manifest.sort_rows(rows)
    split, note = manifest_splits(rows)
    recorded = manifest.recorded()
    sets_ = np.array(rows["set"], dtype=object)
    gz2 = np.array(rows["gz2"], dtype=object)
    split_a = np.array(split, dtype=object)
    extra = sets_ != "gz2"
    if dict(Counter(s for s, x in zip(rows["set"], split) if x == "train")) != recorded["counts"]["train_rows_per_set"]:
        raise AssertionError("the written lists do not give the recorded training rows per set")
    runs = runs_read_the_manifest(recorded)
    if not runs or not all(r["fingerprint_matches"] and r["rows_match"] for r in runs):
        raise AssertionError(f"a more-data run did not read the recorded manifest: {runs}")
    lost = coords.missing(rows["ra"], rows["dec"])
    train = np.flatnonzero(extra & (split_a == "train"))
    if lost[train].any():
        raise AssertionError("a training row has no position")
    pts = coords.unit(rows["ra"], rows["dec"])
    targets = {"Galaxy Zoo 2 test split": np.flatnonzero(gz2 == "test"),
               "Galaxy Zoo 2 validation pool": np.flatnonzero(gz2 == "val")}
    base = {"decided_after_test_scores_seen": "yes", "protocol": PROTOCOL,
            "manifest_fingerprint": recorded["fingerprints"]["all"]}
    out = []
    leaks = []
    # (a) training rows near a held-out galaxy, expected 0
    for tname, t in targets.items():
        for radius in A5_RADII:
            i, j, _, _ = crossmatch.pairs_within(pts[train], pts[t], radius)
            for name in ("all",) + manifest.EXTRA:
                keep = np.ones(len(i), bool) if name == "all" else sets_[train[i]] == name
                n_rows = int(len(np.unique(i[keep])))
                out.append(dict(base, part="a", near=tname, radius_arcsec=radius, set=name, published="", split="train",
                                note="training rows of the other campaigns (what the more-data runs read)",
                                rows=n_rows, gz2_galaxies=int(len(np.unique(j[keep]))), expected=0))
                if n_rows and name == "all":
                    leaks.append(f"{n_rows} training rows within {radius:g} arcsec of the {tname}")
    # (b) where other images of the test galaxies went
    t = targets["Galaxy Zoo 2 test split"]
    others = np.flatnonzero(extra & ~lost)
    i, j, _, _ = crossmatch.pairs_within(pts[others], pts[t], manifest.IDENTITY_ARCSEC)
    place = Counter()
    gal = {}
    for r, g in zip(others[i].tolist(), j.tolist()):
        k = (rows["set"][r], rows["published"][r], split[r], note[r])
        place[k] += 1
        gal.setdefault(k, set()).add(g)
    for k in sorted(place):
        out.append(dict(base, part="b", near="Galaxy Zoo 2 test split", radius_arcsec=manifest.IDENTITY_ARCSEC, set=k[0],
                        published=k[1], split=k[2], note=k[3], rows=place[k], gz2_galaxies=len(gal[k]),
                        expected="", comment="rows of other campaigns within the identity radius of a test galaxy"))
    # (c) dropped rows by distance to a held-out galaxy
    held = np.concatenate([targets["Galaxy Zoo 2 test split"], targets["Galaxy Zoo 2 validation pool"]])
    pub_train = np.flatnonzero(extra & (np.array(rows["published"], dtype=object) == "train") & ~lost)
    within = {}
    for radius in A5_RADII:
        i, _, _, _ = crossmatch.pairs_within(pts[pub_train], pts[held], radius)
        within[radius] = set(pub_train[np.unique(i)].tolist())
    band = Counter()
    for r in pub_train.tolist():
        b = (f"<= {A5_RADII[0]:g}" if r in within[A5_RADII[0]] else
             f"{A5_RADII[0]:g}-{A5_RADII[1]:g}" if r in within[A5_RADII[1]] else f"> {A5_RADII[1]:g}")
        band[(rows["set"][r], b, split[r], note[r])] += 1
    for k in sorted(band):
        out.append(dict(base, part="c", near="held-out Galaxy Zoo 2 galaxy (test split or validation pool)",
                        radius_arcsec=k[1], set=k[0], published="train", split=k[2], note=k[3], rows=band[k],
                        expected="", comment="published-train rows of the other campaigns by distance to the nearest "
                                             "held-out galaxy and by where the manifest put them"))
    listed = Counter((r["set"], r["note"]) for r in recorded["counts"]["rows"] if r["split"] == "dropped" for _ in range(r["rows"]))
    got = Counter()
    for k, c in band.items():
        if k[2] == "dropped":
            got[(k[0], k[3])] += c
    # published-test rows, dropped as Galaxy Zoo 2 training galaxies, are in none of the bands
    published = np.array(rows["published"], dtype=object)
    for r in np.flatnonzero(extra & (published == "test") & (split_a == "dropped")).tolist():
        got[(rows["set"][r], note[r])] += 1
    for (name, why), c in sorted(listed.items()):
        if got[(name, why)] != c:
            raise AssertionError(f"dropped rows of {name} ({why}): {got[(name, why)]} here, {c} in the manifest")
        twin = why.startswith("twin of a gz2 training galaxy")
        out.append(dict(base, part="c", near="", radius_arcsec="", set=name, published="test" if twin else "train",
                        split="dropped", note=why, rows=c, expected=got[(name, why)],
                        comment=("manifest count reconciled with the manifest's published-test rows: a row of a "
                                 "published test split whose galaxy is a Galaxy Zoo 2 training galaxy is neither "
                                 "tested nor trained on, so it is in none of the bands above (published-train rows)"
                                 if twin else "manifest count reconciled with the rows above")))
    n_listed, n_dropped = sum(listed.values()), sum(1 for x in split_a if x == "dropped")
    if n_listed != n_dropped or sum(got.values()) != n_listed:
        raise AssertionError(f"dropped rows: {sum(got.values())} reconciled, {n_listed} in the manifest, "
                             f"{n_dropped} in the written lists")
    out.append(dict(base, part="c", near="", radius_arcsec="", set="all", published="", split="dropped", note="",
                    rows=n_dropped, expected=n_listed,
                    comment="every dropped row of the written lists (extra/splits/dropped.txt): the published-train "
                            "rows reconciled above and the published-test twins of Galaxy Zoo 2 training galaxies"))
    # (d) second images of Galaxy Zoo 2 training galaxies (Revision 2, gap 3)
    gz2_train = np.flatnonzero(gz2 == "train")
    if not len(gz2_train):
        raise AssertionError("no Galaxy Zoo 2 training galaxy in the catalogue")
    radius = A5_RADII[0]
    i, j, _, _ = crossmatch.pairs_within(pts[train], pts[gz2_train], radius)
    for name in ("all",) + manifest.EXTRA:
        keep = np.ones(len(i), bool) if name == "all" else sets_[train[i]] == name
        total = len(train) if name == "all" else int((sets_[train] == name).sum())
        n_rows = int(len(np.unique(i[keep])))
        out.append(dict(base, part="d", near="Galaxy Zoo 2 training galaxy", radius_arcsec=radius, set=name,
                        published="", split="train", rows=n_rows, gz2_galaxies=int(len(np.unique(j[keep]))),
                        training_rows_of_set=total, share_of_training_rows=n_rows / total if total else None,
                        note="training rows of the other campaigns (what the more-data runs read)",
                        comment="second images of galaxies already in training, not leakage (Revision 2, gap 3, a view "
                                "chosen after the Revision 1 numbers were known); gz2_galaxies: distinct Galaxy Zoo 2 "
                                "training galaxies with such a row"))
    for r in runs:
        out.append(dict(base, part="training records", set="; ".join(f"{k} {v}" for k, v in r["rows_per_set"].items()), note=r["run"],
                        split="train", rows=sum(r["rows_per_set"].values()),
                        comment=f"treatment {r['treatment']}; manifest fingerprint and rows per set as recorded: "
                                f"{r['fingerprint_matches'] and r['rows_match']}"))
    cols = ["part", "near", "radius_arcsec", "set", "published", "split", "note", "rows", "gz2_galaxies", "expected",
            "training_rows_of_set", "share_of_training_rows", "comment", "manifest_fingerprint",
            "decided_after_test_scores_seen", "protocol"]
    path = write_csv("leakage_check.csv", cols, out)
    for r in out:
        if r["part"] == "a" and r["set"] == "all":
            print(f"(a) {r['near']}, within {r['radius_arcsec']:g} arcsec: {r['rows']} training rows")
    if leaks:
        raise LeakageFound("; ".join(leaks))
    return [path]


# Revision 2: A6, A7, A8

REV2 = "Revision 2: a view chosen after the Revision 1 numbers were known"
Z_CLIP = (0.01, 0.99)
NLL_CLIP = 0.001
CONF_N, CONF_SHARE = 20, 0.8
A6_THRESHOLDS = (2, 10)


def row_sets(split_sets):
    """(split, labels, sets with the mean predictor, names that get rows, draws)"""
    for split, sets, row_names in split_sets:
        lab = labels(split)
        mean_name = "/".join(MEAN_PREDICTOR)
        yield (split, lab, [s for s in sets if s.name in row_names or s.name == mean_name], row_names,
               draws(len(lab.ids)))


def counts_of(lab: Labels) -> np.ndarray:
    """Vote counts k = y n, 0 where unasked."""
    yn = np.where(lab.asked, lab.y * lab.n, 0.0)
    k = np.round(yn)
    if np.abs(yn - k).max() > 1e-3:
        raise AssertionError(f"a label times its votes is {np.abs(yn - k).max()} from an integer")
    return k


def a6(split_sets, n_resamples: int = N_RESAMPLES) -> list[Path]:
    from vlm.data import QUESTION_SLICES

    qsl = list(QUESTION_SLICES.items())
    z_rows, nll_rows, conf_rows = [], [], []
    for split, lab, sets, row_names, w in row_sets(split_sets):
        N = len(lab.ids)
        k = counts_of(lab)
        sm = Sums(w)
        for t in A6_THRESHOLDS:
            cells_t = lab.asked & (lab.n >= t)
            for q, sl in qsl + [("all", slice(0, 30))]:
                sm.add(("cells", q, t), cells_t[:, sl].sum(1))
            v_all, e_all = np.zeros(N), np.zeros(N)
            for j, (q, sl) in enumerate(qsl):
                g = lab.asked[:, sl].all(1) & (lab.votes[:, j] >= t)
                v = np.where(g, lab.votes[:, j], 0).astype(np.float64)
                y = np.where(g[:, None], np.nan_to_num(lab.y[:, sl]), 0.0)
                ent = -np.where(y > 0, k[:, sl] * np.log(np.where(y > 0, y, 1.0)), 0.0).sum(1)
                sm.add(("votes", q, t), v)
                sm.add(("ent", q, t), ent)
                v_all += v
                e_all += ent
            sm.add(("votes", "all", t), v_all)
            sm.add(("ent", "all", t), e_all)
        conf_g = {}
        for j, (q, sl) in enumerate(qsl):
            y = lab.y[:, sl]
            g = (lab.votes[:, j] >= CONF_N) & lab.asked[:, sl].all(1) & (np.nan_to_num(y).max(1) >= CONF_SHARE)
            conf_g[q] = g
            sm.add(("conf", q), g)
        sm.add(("conf", "all"), sum(conf_g.values()))
        clipped = {}
        for s in sets:
            f = s.f
            fc = np.clip(f, *Z_CLIP)
            z2 = np.where(lab.asked, (np.nan_to_num(lab.y) - f) ** 2 * lab.n / (fc * (1 - fc)), 0.0)
            out = (f < Z_CLIP[0]) | (f > Z_CLIP[1])
            for t in A6_THRESHOLDS:
                cells_t = lab.asked & (lab.n >= t)
                for q, sl in qsl + [("all", slice(0, 30))]:
                    sm.add(("z2", s.name, q, t), np.where(cells_t[:, sl], z2[:, sl], 0.0).sum(1))
                    clipped[(s.name, q, t)] = int((out[:, sl] & cells_t[:, sl]).sum())
                tot = np.zeros(N)
                for j, (q, sl) in enumerate(qsl):
                    g = lab.asked[:, sl].all(1) & (lab.votes[:, j] >= t)
                    p = np.clip(f[:, sl], NLL_CLIP, 1.0)
                    p = p / p.sum(1, keepdims=True)
                    nll = np.where(g, -(k[:, sl] * np.log(p)).sum(1), 0.0)
                    tot += nll
                    sm.add(("nll", s.name, q, t), nll)
                sm.add(("nll", s.name, "all", t), tot)
            hits_all = np.zeros(N)
            for j, (q, sl) in enumerate(qsl):
                hit = conf_g[q] & (f[:, sl].argmax(1) == np.nan_to_num(lab.y[:, sl]).argmax(1))
                hits_all += hit
                sm.add(("hit", s.name, q), hit)
            sm.add(("hit", s.name, "all"), hits_all)
        sm.run()
        mean_name = "/".join(MEAN_PREDICTOR)
        for s in sets:
            if s.name not in row_names:
                continue
            base = dict(common(split, N), set=s.name, job=s.job, stage=s.stage, approach=s.approach,
                        n_resamples=n_resamples, seed=SEED)
            for t in A6_THRESHOLDS:
                for q, _ in qsl + [("all", None)]:
                    cp, cb = sm(("cells", q, t))
                    if not cp:
                        continue
                    zp, zb = sm(("z2", s.name, q, t))
                    row = dict(base, question=q, min_votes=t, n_cells=int(cp), n_cells_clipped=clipped[(s.name, q, t)],
                               note=f"{REV2}; z = (y - f) / sqrt(f_c (1 - f_c) / n), f_c = clip(f, 0.01, 0.99), f as the "
                                    "scorer takes it; about 1 = at the counting limit under the binomial model; the clip "
                                    "bounds the weight of confident wrong answers")
                    with_ci(row, "mean_z2", zp / cp, ratio(zb, cb))
                    z_rows.append(row)
                    vp, vb = sm(("votes", q, t))
                    if not vp:
                        continue
                    lp, lb = sm(("nll", s.name, q, t))
                    ep, eb = sm(("ent", q, t))
                    mp_, mb_ = sm(("nll", mean_name, q, t)) if ("nll", mean_name, q, t) in sm.keys else (np.nan, None)
                    row = dict(base, question=q, min_votes=t, n_votes=int(vp),
                               note=f"{REV2}; multinomial reading, not the Dirichlet-multinomial used elsewhere in the "
                                    "literature; no model here was trained on it; predicted fractions clipped to "
                                    "[0.001, 1] and divided by their sum within the question; k = y n; per vote = summed "
                                    "over galaxies / summed votes; label entropy = the same with p = y (0 log 0 = 0), the "
                                    "lower limit")
                    with_ci(row, "nll_per_vote", lp / vp, ratio(lb, vb))
                    with_ci(row, "label_entropy_per_vote", ep / vp, ratio(eb, vb))
                    if mb_ is not None:
                        with_ci(row, "mean_predictor_nll_per_vote", mp_ / vp, ratio(mb_, vb))
                    with_ci(row, "nll_minus_entropy_per_vote", (lp - ep) / vp, ratio(lb - eb, vb))
                    nll_rows.append(row)
            for q, _ in qsl + [("all", None)]:
                dp, db = sm(("conf", q))
                if not dp:
                    continue
                hp, hb = sm(("hit", s.name, q))
                row = dict(base, question=q, n_galaxies_confident=int(dp),
                           note=f"{REV2}; galaxies with n >= {CONF_N} on the question and a leading vote share >= "
                                f"{CONF_SHARE}; predicted leading answer = largest value as the scorer takes it, ties to "
                                "the first-listed answer; 'all': pooled over (galaxy, question) pairs")
                with_ci(row, "accuracy", hp / dp, ratio(hb, db))
                if ("hit", mean_name, q) in sm.keys:
                    row["mean_predictor_accuracy"] = float(sm(("hit", mean_name, q))[0] / dp)
                conf_rows.append(row)
    head = ["set", "job", "stage", "approach", "split", "n_galaxies", "question"]
    tail = ["note", "n_resamples", "seed", "decided_after_test_scores_seen", "protocol"]
    z_cols = head + ["min_votes", "n_cells", "n_cells_clipped", "mean_z2", "mean_z2_lo", "mean_z2_hi"] + tail
    nll_cols = head + ["min_votes", "n_votes", "nll_per_vote", "nll_per_vote_lo", "nll_per_vote_hi",
                       "mean_predictor_nll_per_vote", "mean_predictor_nll_per_vote_lo", "mean_predictor_nll_per_vote_hi",
                       "label_entropy_per_vote", "label_entropy_per_vote_lo", "label_entropy_per_vote_hi",
                       "nll_minus_entropy_per_vote", "nll_minus_entropy_per_vote_lo", "nll_minus_entropy_per_vote_hi"] + tail
    conf_cols = head + ["n_galaxies_confident", "accuracy", "accuracy_lo", "accuracy_hi", "mean_predictor_accuracy"] + tail
    return [write_csv("normalised_errors.csv", z_cols, z_rows), write_csv("count_likelihood.csv", nll_cols, nll_rows),
            write_csv("confident_accuracy.csv", conf_cols, conf_rows)]


def tree_reach(f: np.ndarray, normalise: bool) -> tuple[np.ndarray, np.ndarray]:
    """Predicted share of volunteers reaching each question (N, 10), and the answer shares used.

    A question's reach sums reach(p) f(b) over the answers (p, b) that lead to it (``search/question_tree.py``).
    ``normalise`` divides the shares by their sum per question first.
    """
    from search.question_tree import FIRST_QUESTION, FOLLOW_UP
    from vlm.data import QUESTIONS, QUESTION_SLICES

    names = list(QUESTION_SLICES)
    g = np.array(f, dtype=np.float64)
    if normalise:
        for sl in QUESTION_SLICES.values():
            s = g[:, sl].sum(1, keepdims=True)
            g[:, sl] = np.where(s > 0, g[:, sl] / np.where(s > 0, s, 1.0), 1.0 / (sl.stop - sl.start))
    parents = {q: [(p, a) for (p, a), nxt in FOLLOW_UP.items() if q in nxt] for q in names}
    reach = {FIRST_QUESTION: np.ones(len(g))}
    while len(reach) < len(names):
        moved = False
        for q in names:
            if q not in reach and parents[q] and all(p in reach for p, _ in parents[q]):
                reach[q] = sum(reach[p] * g[:, QUESTION_SLICES[p].start + list(QUESTIONS[p]).index(a)]
                               for p, a in parents[q])
                moved = True
        if not moved:
            raise AssertionError("the question tree has a cycle or an unreachable question")
    return np.stack([reach[q] for q in names], 1), g


def tree_paths() -> str:
    from search.question_tree import FIRST_QUESTION, FOLLOW_UP
    from vlm.data import QUESTIONS

    out = []
    for q in QUESTIONS:
        if q == FIRST_QUESTION:
            out.append(f"{q}: first")
            continue
        lead = {}
        for (p, a), nxt in FOLLOW_UP.items():
            if q in nxt:
                lead.setdefault(p, []).append(a)
        out.append(f"{q}: " + " or ".join(f"{p} = {'any' if set(a) == set(QUESTIONS[p]) else '/'.join(a)}"
                                           for p, a in lead.items()))
    return "; ".join(out)


def a7(split_sets, n_resamples: int = N_RESAMPLES) -> list[Path]:
    qa = question_of_answer()
    out = []
    finals = first_comparison_finals()
    split, sets, row_names = split_sets[0]
    if split != "test":
        raise AssertionError("A7 is on the full test split")
    lab = labels(split)
    N = len(lab.ids)
    k = counts_of(lab)
    n_root = lab.votes[:, 0].astype(np.float64)
    if (n_root < 1).any():
        raise AssertionError("a galaxy with no vote on the first question")
    y_cum = k / n_root[:, None]
    # a few galaxies have more votes on a later question than on the first
    over = int((lab.votes > lab.votes[:, :1]).any(1).sum())
    over_values = int((y_cum > 1).sum())
    # reading (iii), addendum to Revision 2
    y_cum3 = k / lab.votes.max(1).astype(np.float64)[:, None]
    changed_values = int((y_cum3 != y_cum).sum())
    w = draws(N)
    sm = Sums(w)
    sm.add(("cells",), np.full(N, 30.0))
    names = []
    for s in sets:
        if s.name not in row_names:
            continue
        names.append(s)
        for reading in ("i", "ii"):
            reach, g = tree_reach(s.f, reading == "ii")
            f_cum = g * reach[:, qa]
            sm.add(("se", s.name, reading), ((f_cum - y_cum) ** 2).sum(1))
            if reading == "i":
                sm.add(("se", s.name, "iii"), ((f_cum - y_cum3) ** 2).sum(1))
        sm.add(("se_scorer", s.name), np.where(lab.asked, (s.f - np.nan_to_num(lab.y)) ** 2, 0.0).sum(1))
    sm.run()
    cp, cb = sm(("cells",))
    cells_c = lab.asked.sum()
    rmse = {}
    for s in names:
        row = dict(common(split, N), set=s.name, job=s.job, stage=s.stage, approach=s.approach,
                   first_comparison_final="yes" if s.name in finals else "", n_values=int(cp),
                   n_resamples=n_resamples, seed=SEED)
        row["label_values_changed_iii"] = changed_values
        for reading in ("i", "ii", "iii"):
            p, b = sm(("se", s.name, reading))
            with_ci(row, f"rmse_cumulative_{reading}", np.sqrt(p / cp), np.sqrt(ratio(b, cb)))
        p, _ = sm(("se_scorer", s.name))
        check_scorer(s, lab, p / cells_c)
        row["rmse_experiment_metric"] = float(np.sqrt(p / cells_c))
        rmse[s.name] = row
        out.append(row)
    fin = [n for n in rmse if n in finals]
    listed = listed_finals(fin)
    for suffix, names_ in (("", fin), ("_list", [n for n in fin if n in listed])):   # readings of the A1 addendum
        for key in ("rmse_cumulative_i", "rmse_cumulative_ii", "rmse_cumulative_iii", "rmse_experiment_metric"):
            r = rankdata(np.array([rmse[n][key] for n in names_]))
            for n, v in zip(names_, r):
                rmse[n]["rank_among_finals_" + key.replace("rmse_", "") + suffix] = float(v)
    agree = {key: places_agree({n: rmse[n][f"rank_among_finals_{key}"] for n in fin},
                               {n: rmse[n][f"rank_among_finals_{key}_list"] for n in fin if n in listed})
             for key in ("experiment_metric", "cumulative_i", "cumulative_ii", "cumulative_iii")}
    finals_note = (f"; rank_among_finals_* rank among the {len(fin)} sets of the rule's reading of the first-comparison "
                   f"finals (every stage with a full-test RMSE in its job's record), rank_among_finals_*_list among "
                   f"the {len(listed)} finals named in its list, empty outside them; the definition's two readings are "
                   "in the protocol's A1 addendum; the two rankings name the same sets at places 1 to "
                   + ", ".join(f"{agree[k]} ({k.replace('_', ' ')})" for k in agree))
    for row in out:
        row["note"] = (f"{REV2}; f_cum(a) = f(a) x the predicted share reaching a's question, down the repository's "
                       "tree (search/program_api.py FOLLOW_UP); (i) f as the scorer takes it, (ii) f divided by its sum "
                       "within each question first; y_cum = k_a / n_root (n_root: votes on smooth-or-featured); all 30 "
                       "values of every galaxy, unreached questions at y_cum = 0. 30 answers not 37, raw not "
                       "user-weighted fractions, the published test split of this dataset not the challenge's sample: "
                       "NOT comparable with published challenge scores; it shows only how much of the gap between "
                       "about 0.17 here and about 0.07 there is the scoring rule. "
                       f"{over} galaxies have a later question with more votes than the first (by 1 or 2), kept as "
                       f"defined ({over_values} values of y_cum above 1); reading (iii), added afterwards by the "
                       "addendum to Revision 2: n_root = the largest vote count over the galaxy's questions, f as in "
                       f"(i) ({changed_values} label values differ from (i)). Paths: " + tree_paths() + finals_note)
    cols = ["set", "job", "stage", "approach", "split", "n_galaxies", "first_comparison_final", "n_values",
            "rmse_cumulative_i", "rmse_cumulative_i_lo", "rmse_cumulative_i_hi", "rmse_cumulative_ii",
            "rmse_cumulative_ii_lo", "rmse_cumulative_ii_hi", "rmse_cumulative_iii", "rmse_cumulative_iii_lo",
            "rmse_cumulative_iii_hi", "label_values_changed_iii", "rmse_experiment_metric",
            "rank_among_finals_cumulative_i", "rank_among_finals_cumulative_ii", "rank_among_finals_cumulative_iii",
            "rank_among_finals_experiment_metric",
            "note", "n_resamples", "seed", "decided_after_test_scores_seen", "protocol",
            "rank_among_finals_cumulative_i_list", "rank_among_finals_cumulative_ii_list",
            "rank_among_finals_cumulative_iii_list", "rank_among_finals_experiment_metric_list"]
    return [write_csv("cumulative_scoring.csv", cols, out)]


def a8(split_sets, n_resamples: int = N_RESAMPLES) -> list[Path]:
    from vlm.data import QUESTIONS, QUESTION_SLICES

    split, sets, row_names = split_sets[0]
    lab = labels(split)
    N = len(lab.ids)
    qn = list(QUESTION_SLICES)
    checks = []
    for q, answer, min_n, reading in (("bar", "yes", 10, "n >= 10"), ("has-spiral-arms", "yes", 10, "(i) n >= 10"),
                                      ("has-spiral-arms", "yes", 1, "(ii) every galaxy asked")):
        j = qn.index(q)
        col = QUESTION_SLICES[q].start + list(QUESTIONS[q]).index(answer)
        g = (lab.votes[:, j] >= min_n) & lab.asked[:, col]
        checks.append((q, answer, min_n, reading, col, g))
    w = draws(N)
    sm = Sums(w)
    for q, answer, min_n, reading, col, g in checks:
        sm.add(("n", q, min_n), g)
        sm.add(("y", q, min_n), np.where(g, np.nan_to_num(lab.y[:, col]), 0.0))
        for s in sets:
            if s.name in row_names:
                sm.add(("f", s.name, q, min_n), np.where(g, s.f[:, col], 0.0))
    sm.run()
    out = []
    for q, answer, min_n, reading, col, g in checks:
        np_, nb = sm(("n", q, min_n))
        yp, yb = sm(("y", q, min_n))
        for s in sets:
            if s.name not in row_names:
                continue
            fp, fb = sm(("f", s.name, q, min_n))
            row = dict(common(split, N), set=s.name, job=s.job, stage=s.stage, approach=s.approach, question=q,
                       answer=answer, galaxies=reading, n_galaxies_counted=int(np_), binned_by="none",
                       n_resamples=n_resamples, seed=SEED)
            with_ci(row, "volunteer_fraction", yp / np_, ratio(yb, nb))
            with_ci(row, "predicted_fraction", fp / np_, ratio(fb, nb))
            with_ci(row, "difference_predicted_minus_volunteers", (fp - yp) / np_, ratio(fb - yb, nb))
            row["note"] = (f"{REV2}; the mean of the '{q}: {answer}' share over the galaxies counted, volunteers' and "
                           "predicted (as the scorer takes it); unbinned: the dataset has no redshift, size or brightness "
                           "column, only id_str, ra, dec, dataset_name (always gz2) and summary (a morphology class "
                           "derived from the votes, not used); raw volunteer labels carry a known classification bias "
                           "with distance, so agreement with the volunteers is agreement with what volunteers said, not "
                           "with the galaxies' true morphology")
            out.append(row)
    cols = ["set", "job", "stage", "approach", "split", "n_galaxies", "question", "answer", "galaxies",
            "n_galaxies_counted", "binned_by", "volunteer_fraction", "volunteer_fraction_lo", "volunteer_fraction_hi",
            "predicted_fraction", "predicted_fraction_lo", "predicted_fraction_hi",
            "difference_predicted_minus_volunteers", "difference_predicted_minus_volunteers_lo",
            "difference_predicted_minus_volunteers_hi", "note", "n_resamples", "seed",
            "decided_after_test_scores_seen", "protocol"]
    return [write_csv("population_check.csv", cols, out)]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv) or ["a1", "a5", "a2", "a3", "a4", "a6", "a7", "a8"]
    if not os.environ.get("GZ2_DIR"):
        print("GZ2_DIR is not set: the labels are needed; nothing written")
        return
    split_sets = main_splits()
    if "a1" in argv:
        a1(split_sets, first_comparison_finals())
    for part in ("a5", "a2", "a3", "a4", "a6", "a7", "a8"):
        if part == "a5" and "a5" in argv and not Path(os.environ.get("GZ_EXTRA_DIR") or "/nonexistent").is_dir():
            # A5 does not download the other campaigns
            print("GZ_EXTRA_DIR is not set or not a folder: the other campaigns' coordinates are needed for A5; "
                  "leakage_check.csv not written")
            continue
        if part in argv and part in globals():
            globals()[part](split_sets)


if __name__ == "__main__":
    main()
