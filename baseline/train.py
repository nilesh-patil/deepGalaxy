"""Train and score the 2018 DenseNet on the same data and with the same scorer as the VLM runs.

    python -m baseline.train --out runs/baseline --train-seconds 24000 --test
    python -m baseline.train --out runs/baseline_smoke --max-steps 100 --val-every 50 --val-n 40 --test --test-n 40

Runs on any Keras 3 backend. JAX is the default, the recorded run used ``KERAS_BACKEND=torch``.

Images go through the 2017-18 steps of ``data.py`` and ``generator.py``: central 250 px crop of the 424 px jpeg,
resize to 75x75, adaptive histogram equalisation, random flips and a rotation by 0 to 44 whole degrees with reflected
edges. A prediction is the mean of ``--mc-passes`` passes with dropout on, like the 2018 ``predict_batch``.

The loss is the mean squared error over the answers that have a target plus the 2018 L2 penalties on weights
(``--activity-l2`` adds the one on layer outputs, see ``densenet_port.py``). The weights with the best validation RMSE
are scored on the test split.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np
from keras import ops

from vlm import data
from vlm.envinfo import environment
from vlm.score import score, scorer_fingerprint

from .densenet_port import INPUT_SHAPE, N_OUTPUTS, get_densenet
from .images import INPUT_PX, SPREAD, Loader, preprocess  # noqa: F401  (preprocess and SPREAD are used by other modules)

assert INPUT_SHAPE[:2] == (INPUT_PX, INPUT_PX)
# copies of a batch per prediction call; with PyTorch, 5 copies of 64 images do not fit in 22 GB because every layer's
# output stays in memory
PASSES_PER_CALL = 5 if keras.backend.backend() == "jax" else 1


def masked_mse(y_true, y_pred):
    """Mean squared error over the answers that have a target. The others are NaN."""
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def compile_model(model, lr: float) -> None:
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss=masked_mse,
                  metrics=[keras.metrics.MeanMetricWrapper(masked_mse, name="mse")])


@contextmanager
def dropout_off(model):
    layers = [layer for layer in model.layers if layer.__class__.__name__ == "AlwaysDropout"]
    rates = [layer.rate for layer in layers]
    for layer in layers:
        layer.rate = 0.0
    model.predict_function = None   # a compiled step has the old rate built in
    try:
        yield
    finally:
        for layer, rate in zip(layers, rates):
            layer.rate = rate
        model.predict_function = None


def predict(model, split, mc_passes: int, batch_size: int, workers: int) -> np.ndarray:
    """The mean of ``mc_passes`` passes with dropout on, or one pass without dropout for ``mc_passes=0``. Batch
    normalisation uses its stored statistics either way."""
    if mc_passes == 0:
        with dropout_off(model):
            return _predict(model, split, 1, 1, batch_size, workers)
    per_call = PASSES_PER_CALL if mc_passes % PASSES_PER_CALL == 0 else 1
    return _predict(model, split, mc_passes, per_call, batch_size, workers)


def _predict(model, split, passes: int, per_call: int, batch_size: int, workers: int) -> np.ndarray:
    out = []
    with Loader(split, workers) as loader:
        for x in loader.eval_batches(batch_size):
            n = len(x)
            if n < batch_size:   # pad to one shape, so the step is compiled once
                x = np.concatenate([x, np.zeros((batch_size - n,) + x.shape[1:], np.float32)])
            tiled = np.tile(x, (per_call, 1, 1, 1))
            total = np.zeros((batch_size, N_OUTPUTS), np.float64)
            for _ in range(passes // per_call):
                total += np.asarray(model.predict_on_batch(tiled), np.float64).reshape(per_call, batch_size, -1).sum(0)
            out.append((total / passes)[:n])
    return np.concatenate(out)


def runtime() -> dict:
    """Backend and device, for the record."""
    name = keras.backend.backend()
    info = {"backend": name, "keras": keras.__version__}
    try:
        if name == "jax":
            import jax

            info["device"] = str(jax.devices()[0])
            info["backend_version"] = jax.__version__
        elif name == "torch":
            import torch

            info["device"] = "cuda" if torch.cuda.is_available() else "cpu"
            info["backend_version"] = torch.__version__
    except Exception as exc:
        info["device"] = f"unknown ({type(exc).__name__})"
    return info


def peak_gpu_gb() -> float | None:
    """Peak GPU memory of this process in GB, or None if the backend does not report it."""
    try:
        if keras.backend.backend() == "torch":
            import torch

            return round(torch.cuda.max_memory_reserved() / 2**30, 2) if torch.cuda.is_available() else None
        if keras.backend.backend() == "jax":
            import jax

            stats = jax.local_devices()[0].memory_stats() or {}
            return round(stats["peak_pool_bytes"] / 2**30, 2) if "peak_pool_bytes" in stats else None
    except Exception:
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=30)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--train-seconds", type=float, help="stop after this much training time (scoring not counted)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-n", type=int)
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--val-every", type=int, help="score the validation subset every N steps (default: once per pass)")
    ap.add_argument("--test", action="store_true", help="also score the test subset and the official test split")
    ap.add_argument("--test-n", type=int, help="smoke tests only: first N images of each test split")
    ap.add_argument("--mc-passes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--activity-l2", action="store_true",
                    help="keep the 2018 L2 penalty on layer outputs (the network then barely trains)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data.start_read_log(out / "ids_read")   # ids of all images the run opens
    keras.utils.set_random_seed(a.seed)
    model = get_densenet(activity_l2=a.activity_l2)
    compile_model(model, a.lr)
    n_params = int(model.count_params())
    train = data.GalaxySplit("train", n=a.train_n, seed=a.seed)
    val = data.GalaxySplit("val", n=a.val_n)
    loader = Loader(train, a.workers)
    feed = loader.training_batches(a.batch_size, a.seed)
    steps_per_pass = len(train) // a.batch_size
    total_steps = a.max_steps or (None if a.train_seconds else int(a.epochs * steps_per_pass))
    val_every = a.val_every or steps_per_pass
    step, losses, penalties, step_times, curve, best = 0, [], [], [], [], None
    train_seconds, mark = 0.0, time.time()
    log = open(out / "train_log.jsonl", "w")

    def check_val():
        nonlocal best
        res = score(predict(model, val, a.mc_passes, a.batch_size, a.workers), val.targets, val.votes)
        curve.append({"step": step, "train_seconds": round(train_seconds, 1), "val_rmse": res["rmse"]})
        log.write(json.dumps(curve[-1]) + "\n")
        log.flush()
        print(f"step {step} val rmse {res['rmse']:.4f}", flush=True)
        if best is None or res["rmse"] < best["val_rmse"]:
            best = dict(curve[-1])
            model.save_weights(str(out / "best.weights.h5"))

    while not ((total_steps and step >= total_steps) or (a.train_seconds and train_seconds >= a.train_seconds)):
        x, y = next(feed)
        ts = time.time()
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)   # loss = mse + penalty terms
        mse, total = float(logs["mse"]), float(logs["loss"])
        step_times.append(time.time() - ts)
        step += 1
        losses.append(mse)
        penalties.append(total - mse)
        train_seconds += time.time() - mark
        if step % 50 == 0:
            log.write(json.dumps({"step": step, "train_seconds": round(train_seconds, 1),
                                  "mse": round(float(np.mean(losses[-50:])), 5),
                                  "l2_terms": round(float(np.mean(penalties[-50:])), 5)}) + "\n")
            log.flush()
            print(f"step {step} mse {np.mean(losses[-50:]):.4f} {train_seconds:.0f}s", flush=True)
        if step % val_every == 0:
            check_val()
        mark = time.time()
    loader.close()
    if not curve or curve[-1]["step"] != step:
        check_val()
    log.close()
    model.save_weights(str(out / "last.weights.h5"))
    last = curve[-1]

    record = {"model": "densenet-2018-port", "params": n_params, "steps": step, "batch_size": a.batch_size,
              "images_seen": step * a.batch_size, "passes_over_train": round(step / steps_per_pass, 2),
              "train_seconds": round(train_seconds, 1),
              "images_per_second": round(step * a.batch_size / train_seconds, 1), "lr": a.lr,
              "optimizer": "Adam, constant learning rate", "activity_l2": a.activity_l2,
              "loss": "masked MSE + the 2018 L2 terms on weights" + (" and on layer outputs" if a.activity_l2 else ""),
              "gpu_seconds_per_step": round(float(np.median(step_times[5:] or step_times)), 4),
              "mc_passes": a.mc_passes, "peak_gpu_gb_reserved": peak_gpu_gb(), **runtime(),
              "val_n": len(val), "val_curve": curve, "val_last": last, "val_best": best,
              "selected": "the weights with the best validation RMSE",
              "scorer": scorer_fingerprint(), "splits": data.splits_fingerprint(),
              "environment": environment()}
    (out / "record.json").write_text(json.dumps(record, indent=1))

    def test_score(split_name: str, tag: str):
        split = data.GalaxySplit(split_name, n=a.test_n)
        t1 = time.time()
        pred = predict(model, split, a.mc_passes, a.batch_size, a.workers)
        record[tag] = dict(score(pred, split.targets, split.votes), n=len(split),
                           predict_seconds=round(time.time() - t1, 1))
        np.save(out / f"{tag}_pred.npy", pred.astype(np.float32))
        (out / "record.json").write_text(json.dumps(record, indent=1))

    if a.test:
        if best["step"] != last["step"]:
            test_score("test_subset", "test_subset_last")
        model.load_weights(str(out / "best.weights.h5"))
        test_score("test_subset", "test_subset_best")
        test_score("test", "test_best")
    record["ids_read"] = data.reads_summary(out / "ids_read")
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({"params": n_params, "steps": step, "images_per_second": record["images_per_second"],
                      "val_rmse_last": last["val_rmse"], "val_rmse_best": best["val_rmse"],
                      "test_subset_rmse": record.get("test_subset_best", {}).get("rmse"),
                      "test_rmse": record.get("test_best", {}).get("rmse")}))


if __name__ == "__main__":
    main()
