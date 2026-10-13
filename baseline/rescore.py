"""Score saved baseline weights again, optionally with fresh batch-norm statistics.

    python -m baseline.rescore --weights runs/baseline/main/last.weights.h5 --out runs/baseline/rescore_last \
        --recalibrate 30 --splits val test_subset test

``--recalibrate N`` recomputes the batch-norm statistics from N batches of training images. The baseline trains at a
constant learning rate and Keras keeps a slow running average (momentum 0.99), so the stored statistics lag behind the
weights and the predictions are clearly worse than the training error.

``--mc-passes N`` (default 50, the recorded procedure) averages N passes with random dropout masks. ``--mc-passes 0``
turns dropout off, also while recalibrating. Nothing is random then, which suits comparing backends or machines, but the
RMSE is not the baseline's number.

The recorded run used ``KERAS_BACKEND=torch`` (default JAX), but weights load under any backend.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .train import dropout_off, predict, preprocess, runtime  # sets the default backend before Keras is imported

import keras  # noqa: E402
import numpy as np  # noqa: E402
from keras import ops  # noqa: E402

from vlm import data  # noqa: E402
from vlm.checks import constant_checks  # noqa: E402
from vlm.envinfo import environment  # noqa: E402
from vlm.score import score, scorer_fingerprint  # noqa: E402

from .densenet_port import get_densenet  # noqa: E402


def recalibrate(model, batches: int, batch_size: int, seed: int = 123) -> None:
    """Set the batch-norm statistics to their mean over ``batches`` training batches, chosen by ``seed`` alone.

    Momentum ``k / (k + 1)`` at batch ``k`` keeps the stored value at the mean of the batches so far.
    """
    norms = [layer for layer in model.layers if layer.__class__.__name__ == "BatchNormalization"]
    train = data.GalaxySplit("train", n=batches * batch_size, seed=seed)
    for k in range(batches):
        x = np.stack([preprocess(train.image(i), True, np.random.default_rng([seed, i]))
                      for i in range(k * batch_size, (k + 1) * batch_size)])
        for layer in norms:
            layer.momentum = k / (k + 1.0)
        model(ops.convert_to_tensor(x), training=True)   # not compiled, so the momentum is read each time
    for layer in norms:
        layer.momentum = 0.99


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recalibrate", type=int, default=0, help="training batches used for fresh batch-norm statistics")
    ap.add_argument("--splits", nargs="+", default=["val"])
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--mc-passes", type=int, default=50, help="0: one pass with dropout off (for comparisons)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="seed of the dropout draws")
    ap.add_argument("--test-n", type=int, help="smoke tests only: first N images of each test split")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data.start_read_log(out / "ids_read")   # notes the id of every image opened
    keras.utils.set_random_seed(a.seed)
    model = get_densenet()
    model.load_weights(a.weights)
    if a.recalibrate:
        if a.mc_passes == 0:
            with dropout_off(model):
                recalibrate(model, a.recalibrate, a.batch_size)
        else:
            recalibrate(model, a.recalibrate, a.batch_size)
    record = {"weights": Path(a.weights).name, "batch_norm_statistics": f"recomputed on {a.recalibrate} training batches"
              if a.recalibrate else "as trained", "mc_passes": a.mc_passes,
              "dropout": "on, mean of the passes" if a.mc_passes else "off (one plain pass; not the recorded procedure)",
              "seed": a.seed, **runtime(),
              "scorer": scorer_fingerprint(), "splits": data.splits_fingerprint(),
              "environment": environment()}
    for name in a.splits:
        split = data.GalaxySplit(name, n=a.val_n if name == "val" else a.test_n)
        t0 = time.time()
        pred = predict(model, split, a.mc_passes, a.batch_size, a.workers)
        record[name] = dict(score(pred, split.targets, split.votes), n=len(split), predict_seconds=round(time.time() - t0, 1))
        record[f"{name}_checks"] = constant_checks(pred, split.targets, split.votes)
        np.save(out / f"{name}_pred.npy", pred.astype(np.float32))
        (out / "record.json").write_text(json.dumps(record, indent=1))
        print(json.dumps({"split": name, "n": len(split), "rmse": record[name]["rmse"],
                          "correlation": record[f"{name}_checks"]["mean_answer_correlation"]}), flush=True)
    record["ids_read"] = data.reads_summary(out / "ids_read")
    (out / "record.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
