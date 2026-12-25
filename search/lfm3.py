"""The tables of the LFM3-VL-2B ladder (``results/protocol_lfm3.md``), written to ``results/tables``.

    python -m search.lfm3

Reads ``results/lfm3/`` (from ``search/lfm3_export.py``), ``results/jobs/lfm3-vl-2b/job.json``, the predictions of the
retrained 2018 network and the dataset labels.

``lfm3_ladder.csv``       RMSE with its interval per protocol row and split
``lfm3_pairs.csv``        paired differences against the reference rows, then the comparisons of the protocol, last
                          those with Qwen3.5 2B and SigLIP 2, which were added later
``lfm3_seeds.csv``        the seeds of the 2-hour runs and their spread
``lfm3_combined.csv``     the combined final, step by step
``lfm3_draft.csv``        the draft-model speed test
``lfm3_text_search.csv``  the rounds of both attempts of the text route's search
``lfm3_gpu_hours.csv``    GPU-hours per step
``lfm3_checks.csv``       recorded against recomputed RMSE, repeated readings, ids read in training, missing passes

Intervals are 10,000 paired resamples of the galaxies, seed 0, not adjusted for the number of comparisons.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np

from . import analysis, predictions
from . import posttraining as pt
from .ladder_common import _ci, write_csv

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("GALAXY_RESULTS") or REPO / "results")
STORE = RESULTS / "lfm3"
JOB = "lfm3-vl-2b"
PROTOCOL = "results/protocol_lfm3.md"
META = {"decided_after_test_scores_seen": "yes", "protocol": PROTOCOL}
META_COLUMNS = list(META)
SPLITS = ("val", "val_pool", "test_subset", "test")
SPLIT_NAMES = {"val": "validation 300", "val_pool": "validation pool", "test_subset": "test subset", "test": "full test"}
AGAIN = "_first300"   # <split>_first300 is a second reading of the first 300 galaxies of <split>
MISSING = {"e4": -32768, "e6": -2 ** 31}
SCALE = {"e4": 10_000.0, "e6": 1_000_000.0}
TOLERANCE = {"e4": analysis.ROUNDED, "e6": 5e-7}   # how far rounding the stored values may move the RMSE
CONSTANT_WITHIN = 0.002   # collapsed if the RMSE is this close to that of the own constant, as in the other tables
REFERENCE_2018 = ("baseline", "recomputed_bn_best")
FREE_TEXT_PRECISION = "mixed (bfloat16)"

# the two ways a reply was generated (results/protocol_lfm3.md, Revision 5)
SHIPPED_PENALTY = "free text, sampling off, the shipped repetition penalty of 1.1"
GREEDY = "free text, greedy (repetition penalty 1.0)"
PENALTY_NOTE = ("the model's shipped generation settings hold a repetition penalty of 1.1, which the generation call "
                "leaves in force unless told otherwise; the search and the prompt optimisation ran with it")

# the protocol applies the grid readings to one request per galaxy whose reply is one of the two grids
RUNG_5_NO_GRID = ("not applicable: the program of the text route's winner asks each question of three numbered "
                  "volunteers, one request each (up to 30 requests per galaxy), and each reply is one letter; no "
                  "request is answered on a grid of numbers. Its own reading is already one of token probabilities: "
                  "the mean over the three requests of the probability of each answer's letter")

# The rows of the protocol. numbers: keys into job.json for a pass without a stored array


def _rows() -> list[dict]:
    rows = []

    def add(row, kind, what, state, reading, name=None, seed=None, numbers=None, note="", absent=""):
        rows.append({"row": row, "kind": kind, "what": what, "state": state, "reading": reading, "name": name,
                     "seed": seed, "numbers": numbers or {}, "note": note, "absent": absent})

    states = {"1": ("the model as shipped, plain prompt", "o"),
              "2": ("the model as shipped, optimised prompt", "d"),
              "4": ("the 20-minute text adapter, optimised prompt (the optimisation kept the plain prompt)", "b")}
    for rung, what in (("1", "plain prompt"), ("2", "optimised prompt"), ("4", "optimised prompt on a 20-minute adapter")):
        state, tag = states[rung]
        add(f"rung {rung}", "rung", what, state, SHIPPED_PENALTY, f"rung{rung}_free_text",
            numbers={"val": (f"{tag}_val_rmse", f"{tag}_val_unparsed")}, note="as it ran: " + PENALTY_NOTE)
        add(f"rung {rung} greedy", "rung", what, state, GREEDY, f"rung{rung}_free_text_greedy",
            note="read again after Revision 5 of the protocol: " + PENALTY_NOTE)
        add(f"rung {rung} D1", "decoding", "constrained output format", state, "grid: the most probable allowed number",
            f"rung{rung}_grid")
        add(f"rung {rung} D2", "decoding", "expected value from token probabilities", state,
            "expected value over the 101 allowed numbers", f"rung{rung}_expected")
        add(f"rung {rung} D2n", "decoding", "expected value, each question divided by its sum", state,
            "expected value, shares of a question summing to 1", f"rung{rung}_expected_normalised")
        if rung == "2":
            add("rung 3", "rung", "program found by the search", "the model as shipped, the search's winning program",
                "the program's own reading", "rung3_program")
    add("rung 5", "rung", "text route: adapter and program searched together, 2-hour final",
        "the 2-hour text adapter with its program", "the program's own reading", "rung5_text_final")
    for tag, what, reading in (("D1", "constrained output format", "grid: the most probable allowed number"),
                               ("D2", "expected value from token probabilities", "expected value over the 101 allowed numbers"),
                               ("D2n", "expected value from token probabilities", "expected value, shares of a question summing to 1")):
        add(f"rung 5 {tag}", "decoding", what, "the 2-hour text adapter with its program", reading, absent=RUNG_5_NO_GRID)
    add("rung 6", "rung", "head on the hidden state, best of a search of 20 runs of 20 minutes (17 heads, 3 text adapters)", "the 20-minute head run",
        "regression head", "rung6_head_20min")
    for seed in (0, 1, 2):
        add(f"rung 7 seed {seed}", "rung", "2-hour final on the settings of rung 6's winner", "the 2-hour head run",
            "regression head", f"rung7_head_seed{seed}", seed=seed,
            note="the model job's own run" if seed == 0 else "the same settings, another seed")
    add("D4", "beside", "the decision model as shipped", "LiquidAI/d1-2B, no training",
        "the model's own output (through its shipped temperature)", "d4_shipped",
        note="a different checkpoint from LFM3-VL-2B: beside the ladder, not a rung of it")
    add("D4 without temperature", "beside", "the decision model as shipped", "LiquidAI/d1-2B, no training",
        "softmax of the option scores without the shipped temperature", "d4_shipped_no_temperature")
    add("D4 mixed precision", "beside", "the decision model as shipped", "LiquidAI/d1-2B, no training",
        "the model's own output, pass in mixed precision", "d4_shipped_mixed_precision",
        note="the pass read before Revision 3; kept beside the single-precision row")
    for seed in (0, 1, 2):
        state = "LiquidAI/d1-2B, 2 hours of training on the vote shares"
        add(f"D5 seed {seed}", "beside", "the decision model adapted to this task", state,
            "softmax of the option scores without the shipped temperature (as trained)", f"d5_seed{seed}", seed=seed)
        add(f"D5 seed {seed} through temperature", "beside", "the decision model adapted to this task", state,
            "through the shipped temperature", f"d5_seed{seed}_temperature", seed=seed)
        add(f"D5 seed {seed} mixed precision", "beside", "the decision model adapted to this task", state,
            "as trained, pass in mixed precision", f"d5_seed{seed}_mixed_precision", seed=seed)
    for row, name, reading in (("reasoning on", "reasoning_on", SHIPPED_PENALTY),
                               ("reasoning on greedy", "reasoning_on_greedy", GREEDY)):
        add(row, "extra", "plain prompt with the model's reasoning left on, at most 1,024 new tokens",
            "the model as shipped, plain prompt", reading + ", the reply after the reasoning block", name,
            note="outside the comparison: the token limit differs")
    return rows


ROWS = _rows()
# members of the combined final
SYMMETRY_ROWS = [{"row": f"rung 7 seed {s} symmetries", "kind": "combined", "what": "2-hour head final read in 8 symmetries",
                  "state": "the 2-hour head run", "reading": "regression head, mean over the 8 symmetries of the image",
                  "name": f"rung7_head_seed{s}_symmetries", "seed": s, "numbers": {}, "note": "a member of the combined final"}
                 for s in (0, 1, 2)]
ROWS = ROWS + SYMMETRY_ROWS
# comparisons of the protocol, beyond the three references of every row: (row, reference row)
NAMED_PAIRS = (
    [(f"rung {r} D1", f"rung {r}") for r in "124"] + [(f"rung {r} D2", f"rung {r}") for r in "124"]
    + [(f"rung {r} D2", f"rung {r} D1") for r in "124"] + [(f"rung {r} D2n", f"rung {r} D2") for r in "124"]
    + [(f"rung {r} D2n", f"rung {r}{other}") for r in "124" for other in ("", " D1", " greedy")]
    + [(f"rung {r} greedy", f"rung {r}") for r in "124"]
    + [(f"rung {r} {d}", f"rung {r} greedy") for r in "124" for d in ("D1", "D2")]
    + [("rung 2 greedy", "rung 1 greedy"), ("rung 3", "rung 2 greedy"), ("rung 4 greedy", "rung 2 greedy"),
       ("rung 5", "rung 4 greedy"), ("rung 6", "rung 4 greedy"), ("reasoning on greedy", "rung 1 greedy"),
       ("reasoning on greedy", "reasoning on"), ("D4", "rung 1 greedy")]
    + [("rung 2", "rung 1"), ("rung 3", "rung 2"), ("rung 4", "rung 2"), ("rung 5", "rung 4"), ("rung 5", "rung 4 D2n"), ("rung 5", "rung 3"),
       ("rung 6", "rung 4"), ("rung 7 seed 0", "rung 6"), ("rung 7 seed 0", "rung 5"), ("reasoning on", "rung 1"),
       ("D4", "rung 1"), ("D4", "D4 without temperature"), ("D4", "D4 mixed precision")]
    + [(f"D5 seed {s}", "D4") for s in (0, 1, 2)] + [(f"D5 seed {s}", f"D5 seed {s} through temperature") for s in (0, 1, 2)]
    + [(f"D5 seed {s}", f"D5 seed {s} mixed precision") for s in (0, 1, 2)]
    + [(f"D5 seed {s}", "rung 7 seed 0") for s in (0, 1, 2)]
    + [(f"rung 7 seed {s}", "rung 7 seed 0") for s in (1, 2)] + [(f"D5 seed {s}", "D5 seed 0") for s in (1, 2)]
    + [(f"rung 7 seed {s} symmetries", f"rung 7 seed {s}") for s in (0, 1, 2)]
)
# (row, job, stage, name of the reference in the table), added after the protocol and written last
COMBINED_FINAL = "combined final"
OTHER_MODEL_PAIRS = (
    [(f"rung 7 seed {s}", "qwen35-2b", "f", "Qwen3.5 2B, 2-hour head final") for s in (0, 1, 2)]
    + [(COMBINED_FINAL, "qwen35-2b", "f", "Qwen3.5 2B, 2-hour head final"),
       ("rung 5", "qwen35-2b", "t", "Qwen3.5 2B, 2-hour text final"),
       (COMBINED_FINAL, "enc-siglip2", "f", "SigLIP 2, 2-hour head final")]
)
OTHER_MODEL_NOTE = ("not named in the protocol, added after every score was seen; another model with the settings its own "
                    "search chose, one run")
COMBINED_NOTE = "; the combined final is three runs read in 8 symmetries, the reference one run read once"


# reading results/lfm3

def manifest() -> dict[tuple[str, str], dict]:
    path = STORE / "MANIFEST.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {(r["name"], r["split"]): r for r in csv.DictReader(fh)}


def split_ids(split: str) -> list[str]:
    return predictions.ids(split[: -len(AGAIN)])[:300] if split.endswith(AGAIN) else predictions.ids(split)


def load(entry: dict) -> np.ndarray:
    """The stored values as float64, NaN where nothing was read."""
    with np.load(STORE / entry["file"]) as z:
        encoding, split = str(z["encoding"][()]), str(z["split"][()])
        if split != entry["split"] or str(z["ids_sha256"][()]) != predictions.ids_sha(split_ids(split)):
            raise AssertionError(f"{entry['file']}: not aligned to the ids of {split}")
        values = z["values"]
    if values.shape != (len(split_ids(split)), predictions.N_ANSWERS):
        raise AssertionError(f"{entry['file']}: shape {values.shape}")
    return np.where(values == MISSING[encoding], np.nan, values.astype(np.float64) / SCALE[encoding])


def record(entry: dict) -> dict:
    return json.loads((STORE / entry["record"]).read_text())


def other_record(name: str) -> dict | None:
    path = STORE / "records" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def recorded_rmse(rec: dict, key: str) -> float | None:
    for field in ("result", "results"):
        block = rec.get(field)
        if isinstance(block, dict):
            if isinstance(block.get(key), dict) and "rmse" in block[key]:
                return float(block[key]["rmse"])
            if key == "pred" and "rmse" in block:
                return float(block["rmse"])
    if key == "pred" and isinstance(rec.get("val"), dict) and "rmse" in rec["val"]:
        return float(rec["val"]["rmse"])
    return None


def encoding_of(entry: dict) -> str:
    return "e4" if "int16" in entry["encoding"] else "e6"


# scores

SAME = 1e-12   # closer RMSEs are the same sum added up in another order


class Scores:
    """Per-galaxy squared errors and resampled RMSEs per split, each computed once."""

    def __init__(self):
        self._errors: dict = {}
        self._boots: dict = {}

    def errors(self, tag, split: str, pred: np.ndarray):
        if (tag, split) not in self._errors:
            targets, votes = pt.labels(split)
            self._errors[(tag, split)] = analysis.per_galaxy(pred, targets, votes)
        return self._errors[(tag, split)]

    def resampled(self, tag, split: str) -> np.ndarray:
        """RMSE on the 10,000 resamples of ``analysis.resampled_rmse``. Drawing is the slow part, so all sets of the
        split known so far are done together."""
        if (tag, split) not in self._boots:
            waiting = [k for k in self._errors if k[1] == split and k not in self._boots]
            cells = self._errors[(tag, split)][1]
            assert all(np.array_equal(self._errors[k][1], cells) for k in waiting)
            with np.errstate(divide="ignore", invalid="ignore"):
                boots = analysis.resampled_rmse(np.stack([self._errors[k][0] for k in waiting]), cells)
            self._boots.update(zip(waiting, boots))
        return self._boots[(tag, split)]

    def interval(self, tag, split: str) -> dict:
        lo, hi = _ci(self.resampled(tag, split))
        return {"rmse": rmse_of(*self._errors[(tag, split)]), "rmse_lo": lo, "rmse_hi": hi}

    def paired(self, tag, reference, split: str) -> dict:
        """RMSE(tag) - RMSE(reference) with its interval. Differences under ``SAME`` become zero, since the sign of a
        rounding error depends on the processor."""
        deltas = self.resampled(tag, split) - self.resampled(reference, split)
        deltas = np.where(np.abs(deltas) < SAME, 0.0, deltas)
        lo, hi = _ci(deltas)
        a, b = rmse_of(*self._errors[(tag, split)]), rmse_of(*self._errors[(reference, split)])
        return {"rmse_a": a, "rmse_b": b, "delta": a - b if abs(a - b) >= SAME else 0.0, "delta_lo": lo, "delta_hi": hi,
                "share_below_zero": float(np.mean(deltas < 0)), "n_resamples": analysis.N_RESAMPLES, "seed": analysis.SEED}


def rmse_of(sq: np.ndarray, cells: np.ndarray) -> float:
    return math.sqrt(float(sq.sum()) / float(cells.sum()))


def own_constant(pred: np.ndarray) -> np.ndarray:
    """Each answer replaced by its mean over the galaxies."""
    filled = pt.filled(pred)
    return np.tile(filled.mean(axis=0), (len(filled), 1))


def mean_predictor(n: int) -> np.ndarray:
    from vlm.data import train_answer_means

    return np.tile(train_answer_means().astype(np.float64), (n, 1))


def answer_correlation(pred: np.ndarray, split: str) -> float:
    from vlm.checks import constant_checks

    targets, votes = pt.labels(split)
    return constant_checks(pred, targets, votes)["mean_answer_correlation"]


class Arrays:
    """The arrays by (row, split). The first 300 rows of a validation-pool pass stand in for a missing validation-300
    pass."""

    def __init__(self):
        self.manifest = manifest()
        self.by_row = {r["row"]: r for r in ROWS}
        self._cache: dict = {}

    def entry(self, row: str, split: str) -> tuple[dict | None, bool]:
        name = self.by_row[row]["name"]
        if (name, split) in self.manifest:
            return self.manifest[(name, split)], False
        if split == "val" and (name, "val_pool") in self.manifest:
            return self.manifest[(name, "val_pool")], True
        return None, False

    def get(self, row: str, split: str) -> np.ndarray | None:
        if (row, split) not in self._cache:
            entry, derived = self.entry(row, split)
            pred = None if entry is None else load(entry)
            self._cache[(row, split)] = pt.first_300(pred) if derived and pred is not None else pred
        return self._cache[(row, split)]


# tables

LADDER_COLUMNS = ["row", "kind", "what", "state", "reading", "seed", "split", "n_galaxies", "rmse", "rmse_lo", "rmse_hi",
                  "rmse_recorded", "rmse_own_constant", "collapsed", "against_own_constant", "mean_answer_correlation", "unparsed_values",
                  "galaxies_with_unparsed", "precision", "images_per_second", "note", "record", "prediction_file",
                  *META_COLUMNS]


def job_numbers() -> dict:
    path = RESULTS / "jobs" / JOB / "job.json"
    return (json.loads(path.read_text()).get("numbers") or {}) if path.exists() else {}


def ladder_table(arrays: Arrays, scores: Scores) -> list[dict]:
    numbers, out = job_numbers(), []
    for spec in ROWS:
        if spec.get("absent"):   # named in the protocol but not applicable to this row: one line without numbers
            out.append({"row": spec["row"], "kind": spec["kind"], "what": spec["what"], "state": spec["state"],
                        "reading": spec["reading"], "seed": spec["seed"], "split": "", "note": spec["absent"], **META})
            continue
        for split in SPLITS:
            base = {"row": spec["row"], "kind": spec["kind"], "what": spec["what"], "state": spec["state"],
                    "reading": spec["reading"], "seed": spec["seed"], "split": SPLIT_NAMES[split], **META}
            pred = arrays.get(spec["row"], split)
            if pred is None:
                keys = spec["numbers"].get(split)
                if keys and numbers.get(keys[0]) is not None:   # no stored array, take the figure from job.json
                    out.append({**base, "n_galaxies": len(split_ids(split)), "rmse_recorded": numbers[keys[0]],
                                "unparsed_values": numbers.get(keys[1]), "precision": FREE_TEXT_PRECISION,
                                "note": "from the model job's record; the replies of this pass are not stored as an array",
                                "record": f"results/jobs/{JOB}/job.json ({keys[0]})"})
                continue
            entry, derived = arrays.entry(spec["row"], split)
            rec = record(entry)
            scores.errors(spec["row"], split, pred)
            boot = scores.interval(spec["row"], split)
            got = boot["rmse"]
            want = None if derived else recorded_rmse(rec, entry["key"])
            if want is not None and abs(got - want) > TOLERANCE[encoding_of(entry)]:
                raise AssertionError(f"{entry['file']}: RMSE {got!r} from the stored values, {want!r} recorded")
            const = rmse_of(*scores.errors((spec["row"], "own constant"), split, own_constant(pred)))
            missing = ~np.isfinite(pred)
            speed = (rec.get("predict") or rec.get("pass") or {}).get("images_per_second")
            note = spec["note"]
            if derived:
                note = (note + "; " if note else "") + "the first 300 galaxies of the validation-pool pass"
            if missing.all():
                closed = (rec.get("predict") or {}).get("reasoning_not_closed")
                why = (f"the reasoning block was not closed within the token limit in {closed} of {len(pred)} replies"
                       if closed is not None else "no reply held a value")
                note = (note + "; " if note else "") + f"NO VALUE WAS READ ({why}): the score is the scorer's fill value alone"
            out.append({**base, "n_galaxies": len(pred), "rmse": got, "rmse_lo": boot["rmse_lo"], "rmse_hi": boot["rmse_hi"],
                        "rmse_recorded": want, "rmse_own_constant": const, "collapsed": abs(got - const) <= CONSTANT_WITHIN,
                        "against_own_constant": (f"within {CONSTANT_WITHIN}" if abs(got - const) <= CONSTANT_WITHIN
                                                 else "better" if got < const else "worse"),
                        "mean_answer_correlation": answer_correlation(pred, split), "unparsed_values": int(missing.sum()),
                        "galaxies_with_unparsed": int(missing.any(axis=1).sum()),
                        "precision": rec.get("precision") or FREE_TEXT_PRECISION, "images_per_second": speed, "note": note,
                        "record": f"results/lfm3/{entry['record']}", "prediction_file": f"results/lfm3/{entry['file']}"})
    return out


PAIR_COLUMNS = ["row", "reference", "split", "n_galaxies", "rmse", "rmse_reference", "delta", "delta_lo", "delta_hi",
                "share_below_zero", "n_resamples", "seed", "note", *META_COLUMNS]
FREE_TEXT_AS_RUN = ("rung 1", "rung 2", "rung 4")


def pair_note(row: str, reference: str) -> str:
    if "reasoning on" in row or "reasoning on" in reference:
        return "no value was read in the reasoning-on passes: their score is the scorer's fill value alone"
    if reference in FREE_TEXT_AS_RUN and row in (f"{reference} D1", f"{reference} D2", f"{reference} D2n"):
        return (f"the repetition penalty is off and the precision is float32 on this side as well: '{reference} greedy' is the "
                "reference without the penalty")
    if reference.endswith(" greedy") and row.startswith(reference[: -len(" greedy")] + " D"):
        return "the precision differs as well: float32 on this side, mixed (bfloat16) in the free text"
    return ""


def reference_2018(split: str) -> np.ndarray | None:
    job, stage = REFERENCE_2018
    return predictions.load(job, stage, split) if predictions.have(job, stage, split) else None


def pair(row: str, reference: str, split: str, n: int, scores: Scores, tag=None) -> dict:
    """``reference`` is the name in the table, ``tag`` the key of its errors in ``scores`` if that is different."""
    got = scores.paired(row, reference if tag is None else tag, split)
    return {"row": row, "reference": reference, "split": SPLIT_NAMES[split], "n_galaxies": n, "rmse": got["rmse_a"],
            "rmse_reference": got["rmse_b"], "delta": got["delta"], "delta_lo": got["delta_lo"], "delta_hi": got["delta_hi"],
            "share_below_zero": got["share_below_zero"], "n_resamples": got["n_resamples"], "seed": got["seed"],
            "note": pair_note(row, reference), **META}


def references(tag, split: str, pred: np.ndarray, scores: Scores) -> list[tuple[str, object]]:
    """(name, key in ``scores``) of the references of every row, where they exist."""
    scores.errors("mean predictor", split, mean_predictor(len(pred)))
    scores.errors((tag, "own constant"), split, own_constant(pred))
    out = [("mean predictor", "mean predictor"), ("own constant answer", (tag, "own constant"))]
    ref = reference_2018(split)
    if ref is not None:
        scores.errors("2018", split, ref)
        out.append(("retrained 2018 network", "2018"))
    return out


def know_all(arrays: Arrays, scores: Scores) -> None:
    """Compute all errors before the first interval, so that each split is resampled once."""
    for spec in ROWS:
        for split in SPLITS:
            pred = arrays.get(spec["row"], split)
            if pred is not None:
                scores.errors(spec["row"], split, pred)
                references(spec["row"], split, pred, scores)


def combined_final(arrays: Arrays, split: str) -> np.ndarray | None:
    members = [arrays.get(f"rung 7 seed {s} symmetries", split) for s in (0, 1, 2)]
    return None if any(m is None for m in members) else pt.project(pt.filled(np.mean(members, axis=0)))


def other_model_pairs(arrays: Arrays, scores: Scores) -> list[dict]:
    out = []
    for row, job, stage, name in OTHER_MODEL_PAIRS:
        for split in SPLITS:
            a = combined_final(arrays, split) if row == COMBINED_FINAL else arrays.get(row, split)
            if a is None or not predictions.have(job, stage, split):
                continue
            scores.errors(row, split, a), scores.errors((job, stage), split, predictions.load(job, stage, split))
            note = OTHER_MODEL_NOTE + (COMBINED_NOTE if row == COMBINED_FINAL else "")
            out.append({**pair(row, name, split, len(a), scores, (job, stage)), "note": note})
    return out


def pairs_table(arrays: Arrays, scores: Scores) -> list[dict]:
    out = []
    for spec in ROWS:
        for split in SPLITS:
            pred = arrays.get(spec["row"], split)
            if pred is None:
                continue
            scores.errors(spec["row"], split, pred)
            for name, tag in references(spec["row"], split, pred, scores):
                out.append(pair(spec["row"], name, split, len(pred), scores, tag))
    for row, reference in NAMED_PAIRS:
        for split in SPLITS:
            a, b = arrays.get(row, split), arrays.get(reference, split)
            if a is not None and b is not None:
                scores.errors(row, split, a), scores.errors(reference, split, b)
                out.append(pair(row, reference, split, len(a), scores))
    return out + other_model_pairs(arrays, scores)


SEED_COLUMNS = ["family", "split", "seeds", "rmse_seed_0", "rmse_seed_1", "rmse_seed_2", "mean", "lowest", "highest",
                "range", "standard_deviation", "resampling_interval_of_seed_0", "note", *META_COLUMNS]


def seeds_table(arrays: Arrays, scores: Scores) -> list[dict]:
    out = []
    for family, fmt, seeds, note in (("rung 7, 2-hour head final", "rung 7 seed {}", (0, 1, 2), ""),
                                     ("D5, the decision model adapted", "D5 seed {}", (0, 1, 2), ""),
                                     ("rung 5, 2-hour text final", "rung 5", (0,), "one seed was run")):
        for split in SPLITS:
            got = {}
            for seed in seeds:
                pred = arrays.get(fmt.format(seed), split)
                if pred is not None:
                    got[seed] = scores.errors(fmt.format(seed), split, pred)
            if not got:
                continue
            values = {s: rmse_of(*e) for s, e in got.items()}
            row = {"family": family, "split": SPLIT_NAMES[split], "seeds": len(values), "note": note, **META,
                   **{f"rmse_seed_{s}": v for s, v in values.items()}}
            if len(values) == 3:
                v = list(values.values())
                mean = sum(v) / 3
                row.update(mean=mean, lowest=min(v), highest=max(v), range=max(v) - min(v),
                           standard_deviation=math.sqrt(sum((x - mean) ** 2 for x in v) / 2))
            if 0 in got:
                boot = scores.interval(fmt.format(0), split)
                row["resampling_interval_of_seed_0"] = boot["rmse_hi"] - boot["rmse_lo"]
            out.append(row)
    return out


COMBINED_COLUMNS = ["step", "what", "state", "split", "n_galaxies", "rmse", "rmse_lo", "rmse_hi", "delta_to_rung_7_seed_0",
                    "delta_to_rung_7_lo", "delta_to_rung_7_hi", "delta_to_rung_5", "delta_to_rung_5_lo",
                    "delta_to_rung_5_hi", "delta_to_2018_network", "delta_to_2018_lo", "delta_to_2018_hi", "note",
                    *META_COLUMNS]
ROUTE_ROWS = slice(600, 2000)   # positions 601 to 2,000 of the validation pool, which neither route used for selection
MORE_DATA_LEFT_OUT = ("left out: the trainer of the vision-language models reads images through each model's own "
                      "processor from its own dataset class and has one head of 30 outputs; it has no place for the "
                      "shared loader's image cache or for a head per campaign, so the members are the three seeds as "
                      "they are")
ONE_READING = ("no change: the trainer of the vision-language models scores validation galaxies once, at the end of a "
               "run, so each run has one reading")


def route(arrays: Arrays) -> dict | None:
    """Step 1: the route with the lower RMSE on the 1,400 validation-pool galaxies of ``ROUTE_ROWS``."""
    from vlm.score import score

    head, text = arrays.get("rung 7 seed 0", "val_pool"), arrays.get("rung 5", "val_pool")
    if head is None or text is None:
        return None
    targets, votes = pt.labels("val_pool")
    got = {name: score(pred[ROUTE_ROWS], targets[ROUTE_ROWS], votes[ROUTE_ROWS])["rmse"]
           for name, pred in (("head", head), ("text", text))}
    return {"route": min(got, key=lambda k: (got[k], k)), **got}


def combined_table(arrays: Arrays, scores: Scores) -> list[dict]:
    out = []
    chosen = route(arrays)
    if chosen is None:
        note = "not decided yet: it needs the validation-pool passes of the 2-hour head final and of the 2-hour text final"
    else:
        note = (f"RMSE on positions 601 to 2,000 of the validation pool: head {chosen['head']!r}, text {chosen['text']!r}; "
                f"the {chosen['route']} route is taken")
    out.append({"step": "1 route", "what": "the 2-hour head final or the 2-hour text final", "state": "decided" if chosen else "open",
                "split": SPLIT_NAMES["val_pool"], "n_galaxies": ROUTE_ROWS.stop - ROUTE_ROWS.start, "note": note, **META})
    if chosen is not None and chosen["route"] != "head":
        out.append({"step": "2 to 6", "what": "the steps of a text route", "state": "not computed here", **META,
                    "note": "the text route was taken: its members are three seeds of the 2-hour text run, read as "
                            "the protocol says; this table computes the steps of a head route only"})
        return out
    seeds = (0, 1, 2)
    for split in ("val_pool", "test_subset", "test"):
        plain = [arrays.get(f"rung 7 seed {s}", split) for s in seeds]
        symmetric = [arrays.get(f"rung 7 seed {s} symmetries", split) for s in seeds]
        steps = []
        if all(p is not None for p in plain):
            members = np.mean(plain, axis=0)
            steps.append(("2 members", "the plain mean of the three seeds of the 2-hour head final", members, ""))
            steps.append(("3 more training data", "the other campaigns' sets beside Galaxy Zoo 2", None, MORE_DATA_LEFT_OUT))
            steps.append(("4 kept reading", "the best of a run's own validation readings", None, ONE_READING))
            if all(p is not None for p in symmetric):
                turned = np.mean(symmetric, axis=0)
                steps.append(("5 reading at test time", "each image in its 8 symmetries, outputs averaged, then the mean of "
                              "the three seeds", turned, ""))
                steps.append(("6 projection", "each question's values moved to the nearest non-negative values summing to 1",
                              pt.project(pt.filled(turned)), "the combined final"))
        others = [(names, other) for names, other in (
            (("delta_to_rung_7_seed_0", "delta_to_rung_7_lo", "delta_to_rung_7_hi"), plain[0]),
            (("delta_to_rung_5", "delta_to_rung_5_lo", "delta_to_rung_5_hi"), arrays.get("rung 5", split)),
            (("delta_to_2018_network", "delta_to_2018_lo", "delta_to_2018_hi"), reference_2018(split))) if other is not None]
        for names, other in others:
            scores.errors(("combined reference", names[0]), split, other)
        if reference_2018(split) is None and steps:
            step, what, pred, note = steps[0]
            steps[0] = (step, what, pred, "no predictions of the retrained 2018 network are stored for this split: no gap to it here")
        last = None
        for step, _, pred, _ in steps:
            last = pred if pred is not None else last
            scores.errors(("combined", step), split, last)
        last = None
        for step, what, pred, note in steps:
            row = {"step": step, "what": what, "split": SPLIT_NAMES[split], "note": note, **META}
            if pred is None:
                row["state"] = "left out" if step.startswith("3") else "no change"
                pred = last
            else:
                row["state"] = "computed"
            last = pred
            boot = scores.interval(("combined", step), split)
            row.update(n_galaxies=len(pred), rmse=boot["rmse"], rmse_lo=boot["rmse_lo"], rmse_hi=boot["rmse_hi"])
            for (key, lo, hi), _ in others:
                got = scores.paired(("combined", step), ("combined reference", key), split)
                row.update({key: got["delta"], lo: got["delta_lo"], hi: got["delta_hi"]})
            out.append(row)
    return out


DRAFT_COLUMNS = ["pass", "engine", "drafter_flags", "galaxies", "errors", "seconds_per_galaxy", "generated_tokens",
                 "generated_tokens_per_second", "draft_tokens", "draft_tokens_accepted", "share_of_draft_tokens_accepted",
                 "replies_equal_to_first_plain_pass", "rmse_for_information", "unparsed_values", "note", "record",
                 *META_COLUMNS]


def draft_table() -> list[dict]:
    """One row per pass of the draft-model speed test. The engine and the number format of the weights differ from the
    rungs, so the RMSE is for information."""
    summary = other_record("d3_draft_speed")
    if summary is None:
        return []
    passes = summary.get("passes") or {}
    out = []
    for name in summary.get("order_of_passes") or list(passes):
        p = passes[name]
        drafted, accepted = p.get("draft_tokens"), p.get("draft_tokens_accepted")
        out.append({"pass": name, "engine": summary.get("engine"), "drafter_flags": p.get("flags") or "none",
                    "galaxies": p.get("galaxies"), "errors": p.get("errors"),
                    "seconds_per_galaxy": p.get("seconds_per_galaxy"), "generated_tokens": p.get("generated_tokens"),
                    "generated_tokens_per_second": p.get("generated_tokens_per_second"),
                    "draft_tokens": drafted, "draft_tokens_accepted": accepted,
                    "share_of_draft_tokens_accepted": accepted / drafted if drafted else None,
                    "replies_equal_to_first_plain_pass": p.get("replies_equal_to_plain_a"),
                    "rmse_for_information": p.get("rmse_for_information"), "unparsed_values": p.get("unparsed_values"),
                    "note": p.get("note"), "record": "results/lfm3/records/d3_draft_speed.json", **META})
    return out


ATTEMPT_COLUMNS = ["attempt", "round", "generation", "candidate", "based_on", "idea", "state", "failure", "val_rmse",
                   "val_constant_rmse", "val_collapsed", "val_unparsed", "eval_seconds", "winner_of_the_attempt",
                   "attempt_note", "record", *META_COLUMNS]


def text_search_table() -> list[dict]:
    """The rounds of both attempts of the text route's search (Revision 6). The second one chose the winner."""
    both = other_record("text_search_attempts")
    if both is None:
        return []
    out = []
    for attempt in both["attempts"]:
        for r in attempt["rounds"]:
            out.append({**r, "attempt": attempt["attempt"], "attempt_note": attempt["note"],
                        "winner_of_the_attempt": ("yes" if attempt["complete"] and r["round"] == attempt["winner_round"] else
                                                  "no" if attempt["complete"] else "none chosen: the attempt was stopped"),
                        "record": "results/lfm3/records/text_search_attempts.json", **META})
    return out


HOUR_COLUMNS = ["step", "vms", "starts", "gpu_hours", "starts_still_running", "note", "record", *META_COLUMNS]


def hours_table() -> list[dict]:
    """GPU-hours per step (one L4 per VM), set-up and scoring included. No sum while a VM is still running."""
    record = other_record("gpu_hours")
    if record is None:
        return []
    where = {"record": "results/lfm3/records/gpu_hours.json", **META}
    out = [{"step": r["step"], "vms": r["vms"], "starts": r["starts"], "gpu_hours": r["hours"],
            "starts_still_running": r["starts_still_running"], "note": "", **where} for r in record["steps"]]
    out.append({"step": "all steps", "vms": "", "starts": sum(r["starts"] for r in record["steps"]),
                "gpu_hours": "" if record["total_hours"] is None else record["total_hours"],
                "starts_still_running": record["starts_still_running"], "note": record["what"], **where})
    return out


CHECK_COLUMNS = ["check", "row", "split", "value", "limit", "passed", "note", *META_COLUMNS]


def checks_table(arrays: Arrays, scores: Scores) -> list[dict]:
    out = []

    def add(check, row, split, value, limit, passed, note=""):
        out.append({"check": check, "row": row, "split": SPLIT_NAMES.get(split, split), "value": value, "limit": limit,
                    "passed": passed, "note": note, **META})

    seen_records = set()
    for spec in ROWS:
        if spec.get("absent"):
            continue
        for split in SPLITS:
            entry, derived = arrays.entry(spec["row"], split)
            if entry is None:
                if split in ("test_subset", "test") or (split == "val_pool" and spec["kind"] == "beside"):
                    add("the pass is in results/lfm3", spec["row"], split, None, None, False, "not there")
                continue
            if derived:
                continue
            pred, rec = arrays.get(spec["row"], split), record(entry)
            add("galaxies of the split, each exactly once", spec["row"], split, len(pred), len(split_ids(split)),
                len(pred) == len(split_ids(split)))
            want = recorded_rmse(rec, entry["key"])
            if want is not None:
                got = rmse_of(*scores.errors(spec["row"], split, pred))
                limit = TOLERANCE[encoding_of(entry)]
                add("recorded RMSE against the RMSE of the stored values", spec["row"], split, abs(got - want), limit,
                    abs(got - want) <= limit, "the stored values are the pass's own file, rounded as it wrote them")
            again = arrays.manifest.get((spec["name"] + "_again", split + AGAIN))
            if again is not None:
                first, second = pred[:300], load(again)
                same = np.array_equal(first, second, equal_nan=True)
                diff = float(np.nanmax(np.abs(first - second))) if np.isfinite(first - second).any() else 0.0
                add("the first 300 read twice", spec["row"], split, diff, 0.0, bool(same),
                    "largest difference between the two passes' stored values")
            if entry["record"] in seen_records:
                continue
            seen_records.add(entry["record"])
            repeat = rec.get("repeat_of_first")
            if again is None and not isinstance(repeat, dict):
                add("the first 300 read twice", spec["row"], split, None, None, None, "this pass was read once")
            if isinstance(repeat, dict):
                for key, value in repeat.items():
                    if key.startswith("largest_difference"):
                        add("the first 300 read twice", spec["row"], split, value, None, None,
                            key.replace("_", " ") + " (the pass's own record)")
            facts = rec.get("pass") or {}
            for name in ("cache_check", "projection_check"):
                if isinstance(facts.get(name), dict):
                    value, limit = facts[name].get("largest_probability_difference"), facts[name].get("tolerance")
                    add(name.replace("_", " "), spec["row"], split, value, limit,
                        None if value is None or limit is None else value <= limit)
    for name in sorted(p.stem for p in (STORE / "records").glob("*_training.json")) if (STORE / "records").exists() else []:
        train = ((other_record(name) or {}).get("ids_read") or {}).get("train") or {}
        for field in ("in_validation_pool", "in_official_test_split", "in_test_subset"):
            if field in train:
                add("training ids " + field.replace("_", " "), name.replace("_", " "), "", train[field], 0, train[field] == 0)
    return out


def build() -> None:
    arrays, scores = Arrays(), Scores()
    know_all(arrays, scores)
    write_csv("lfm3_ladder.csv", LADDER_COLUMNS, ladder_table(arrays, scores))
    write_csv("lfm3_pairs.csv", PAIR_COLUMNS, pairs_table(arrays, scores))
    write_csv("lfm3_seeds.csv", SEED_COLUMNS, seeds_table(arrays, scores))
    write_csv("lfm3_combined.csv", COMBINED_COLUMNS, combined_table(arrays, scores))
    write_csv("lfm3_draft.csv", DRAFT_COLUMNS, draft_table())
    write_csv("lfm3_text_search.csv", ATTEMPT_COLUMNS, text_search_table())
    write_csv("lfm3_gpu_hours.csv", HOUR_COLUMNS, hours_table())
    write_csv("lfm3_checks.csv", CHECK_COLUMNS, checks_table(arrays, scores))


if __name__ == "__main__":
    build()
