"""Scoring for vote-fraction predictions. FROZEN: experiments call this, they never edit it.

Metric
------
``rmse``: root mean squared error between predicted and volunteer vote
fractions, pooled over every (galaxy, answer) cell whose question received at
least one vote. Cells of questions with zero votes have no target and are not
scored.

Also reported
-------------
``rmse_per_question``  the same RMSE restricted to each question's answers
``rmse_votes10``       pooled RMSE over cells whose question has >= 10 votes
``n_missing``          predicted cells that were NaN (an unparsed answer)

Rules applied to predictions before scoring
-------------------------------------------
* a NaN prediction is replaced by ``1 / k`` where ``k`` is the number of
  answers of that question (a fixed, data-independent fallback);
* predictions are clipped to [0, 1];
* nothing is renormalised.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .data import N_ANSWERS, QUESTION_SLICES, QUESTIONS

SCORER_VERSION = 1


def _uniform_fallback() -> np.ndarray:
    out = np.empty(N_ANSWERS, dtype=np.float64)
    for q, sl in QUESTION_SLICES.items():
        out[sl] = 1.0 / len(QUESTIONS[q])
    return out


def score(pred: np.ndarray, target: np.ndarray, votes: np.ndarray) -> dict:
    """Score ``pred`` (N, 30) against ``target`` (N, 30, NaN where unasked) and ``votes`` (N, 10)."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    votes = np.asarray(votes)
    if pred.shape != target.shape or pred.shape[1] != N_ANSWERS:
        raise ValueError(f"shape mismatch: pred {pred.shape}, target {target.shape}")
    if votes.shape != (pred.shape[0], len(QUESTIONS)):
        raise ValueError(f"votes shape {votes.shape}")

    missing = ~np.isfinite(pred)
    pred = np.where(missing, _uniform_fallback()[None, :], pred)
    pred = np.clip(pred, 0.0, 1.0)

    asked = np.zeros_like(target, dtype=bool)
    votes10 = np.zeros_like(target, dtype=bool)
    for j, (q, sl) in enumerate(QUESTION_SLICES.items()):
        asked[:, sl] = (votes[:, j] >= 1)[:, None]
        votes10[:, sl] = (votes[:, j] >= 10)[:, None]
    asked &= np.isfinite(target)
    votes10 &= asked

    sq = np.where(asked, (pred - np.where(asked, target, 0.0)) ** 2, 0.0)

    def pooled(mask: np.ndarray) -> float:
        n = int(mask.sum())
        return float(np.sqrt(sq[mask].sum() / n)) if n else float("nan")

    per_question = {}
    for q, sl in QUESTION_SLICES.items():
        m = np.zeros_like(asked)
        m[:, sl] = asked[:, sl]
        per_question[q] = pooled(m)

    return {
        "rmse": pooled(asked),
        "rmse_votes10": pooled(votes10),
        "rmse_per_question": per_question,
        "n_galaxies": int(pred.shape[0]),
        "n_cells": int(asked.sum()),
        "n_cells_votes10": int(votes10.sum()),
        "n_missing": int(missing.sum()),
        "n_galaxies_with_missing": int(missing.any(axis=1).sum()),
        "scorer_version": SCORER_VERSION,
    }


def scorer_fingerprint() -> str:
    """Hash of this file, stored in every run record."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def score_file(pred_path: str, split) -> dict:
    """Score a JSONL file of ``{"id": id_str, "pred": [30 floats or null]}`` against a GalaxySplit."""
    by_id = {}
    with open(pred_path) as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                by_id[row["id"]] = row["pred"]
    pred = np.full((len(split), N_ANSWERS), np.nan)
    for i, gid in enumerate(split.ids):
        row = by_id.get(gid)
        if row is not None:
            pred[i] = [np.nan if v is None else v for v in row]
    return score(pred, split.targets, split.votes)


if __name__ == "__main__":
    from .data import GalaxySplit

    path, name = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else None
    print(json.dumps(score_file(path, GalaxySplit(name, n=n)), indent=1))
