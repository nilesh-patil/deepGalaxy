"""Check that a score is better than a constant answer.

Reciting typical vote fractions, whatever the image shows, gets a model close to the error of the mean predictor.
Three numbers show how much of a score is that:

``rmse_constant``            the RMSE with each answer replaced by its mean over the scored images. If it is as low as
                             ``rmse``, the predictions carry nothing about the single image
``mean_answer_correlation``  correlation of predicted and volunteer fractions across images, averaged over the 30
                             answers. An answer whose prediction never changes counts as 0
``share_identical``          share of images that got the most common set of 30 values

Unparsed values and clipping are handled as in the scorer.

    python -m vlm.checks runs/x/predictions.jsonl test_subset
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np

from .data import N_ANSWERS, QUESTION_SLICES, QUESTIONS
from .score import score


def constant_checks(pred: np.ndarray, target: np.ndarray, votes: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    fallback = np.concatenate([np.full(len(a), 1.0 / len(a)) for a in QUESTIONS.values()])
    filled = np.clip(np.where(np.isfinite(pred), pred, fallback[None, :]), 0.0, 1.0)
    constant = np.tile(filled.mean(axis=0), (len(filled), 1))

    asked = np.zeros_like(target, dtype=bool)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        asked[:, sl] = (np.asarray(votes)[:, j] >= 1)[:, None]
    asked &= np.isfinite(target)
    corr, flat = [], 0
    for k in range(N_ANSWERS):
        m = asked[:, k]
        p, t = filled[m, k], target[m, k]
        if m.sum() < 3 or p.std() < 1e-9 or t.std() < 1e-9:
            corr.append(0.0)
            flat += 1
        else:
            corr.append(float(np.corrcoef(p, t)[0, 1]))
    rows = Counter(tuple(np.round(r, 4)) for r in filled)
    return {
        "rmse": score(pred, target, votes)["rmse"],
        "rmse_constant": score(constant, target, votes)["rmse"],
        "mean_answer_correlation": float(np.mean(corr)),
        "answers_never_changing": flat,
        "share_identical": rows.most_common(1)[0][1] / len(filled),
        "n": int(len(filled)),
    }


def read_predictions(path: str, ids: list[str]) -> np.ndarray:
    """Read a JSONL file of ``{"id": ..., "pred": [30 floats or null]}`` in the order of ``ids``."""
    by_id = {}
    with open(path) as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                by_id[row["id"]] = row["pred"]
    pred = np.full((len(ids), N_ANSWERS), np.nan)
    for i, gid in enumerate(ids):
        if by_id.get(gid) is not None:
            pred[i] = [np.nan if v is None else v for v in by_id[gid]]
    return pred


if __name__ == "__main__":
    from .data import GalaxySplit

    split = GalaxySplit(sys.argv[2], n=int(sys.argv[3]) if len(sys.argv) > 3 else None)
    print(json.dumps(constant_checks(read_predictions(sys.argv[1], split.ids), split.targets, split.votes), indent=1))
