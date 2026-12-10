"""Rung 1 of the ladder: the 2018 DenseNet with the activation penalty off, as the baseline job runs it.

The network is ``baseline/densenet_port.py`` unchanged (the 2018 ``densenet_utils.DenseNet`` with
depth 43, 5 dense blocks, growth rate 10, 8 initial filters, dropout 0.25 left on at prediction
time, L2 1e-5 on weights). The recipe is the baseline's: central 250 px crop, resize to 75 px,
adaptive histogram equalisation, random flips and a 0-45 degree rotation; mean squared error over
the answers of questions that were asked; Adam at 1e-3, batch 64; the prediction is the mean of 50
passes with dropout on.

The one difference from the baseline job: this file trains through Keras on the JAX backend (the
training step is compiled as a whole), with loader processes of its own.
"""

import multiprocessing
import os
from collections import deque

import numpy as np
from skimage.exposure import equalize_adapthist
from skimage.transform import resize, rotate

IDEA = "rung 1: the 2018 DenseNet with the activation penalty off, as the baseline runs it (75 px, MSE, Adam 1e-3, dropout averaging)"
CATEGORY = "architecture"
FAMILY = "resnet-densenet"
PRETRAINED = "none"
INPUT_PX = 75
LOSS = "mean squared error on the vote fractions of asked questions, plus the 2018 L2 penalties on weights"

BATCH = 64
LR = 1e-3
SPREAD = 125           # half-width of the central crop taken from the 424 px image
PREDICT_PASSES = 50    # dropout stays on at prediction time; the prediction is the mean of this many passes
PASSES_PER_CALL = 5
WORKERS = 7            # loader processes


def preprocess(img, train, rng=None):
    """Central 250 px crop -> 75 px -> adaptive histogram equalisation (+ flips and a 0-45 degree rotation)."""
    x = np.asarray(img)
    c = x.shape[0] // 2
    x = x[c - SPREAD:c + SPREAD, c - SPREAD:c + SPREAD, :]
    x = resize(x, (INPUT_PX, INPUT_PX))
    x = equalize_adapthist(x)
    if train:
        state = int(rng.integers(0, 4))
        if state in (1, 3):
            x = np.fliplr(x)
        if state in (2, 3):
            x = np.flipud(x)
        x = rotate(x, int(rng.integers(0, 45)), mode="reflect")
    return np.ascontiguousarray(x, dtype=np.float32)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=24):
    """Shuffled batches for ever, with at most ``ahead`` of them being prepared at any time."""
    rng = np.random.default_rng(0)
    pending = deque()

    def rows():
        while True:
            order = rng.permutation(n_rows)
            for lo in range(0, n_rows - BATCH + 1, BATCH):
                yield order[lo:lo + BATCH]

    source = rows()
    while True:
        while len(pending) < ahead:
            pending.append(pool.apply_async(_load_batch, (next(source),)))
        yield pending.popleft().get()


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))
    from baseline.densenet_port import get_densenet

    model = get_densenet()  # 30 sigmoid outputs, activation penalty off
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss=masked_mse,
                  metrics=[keras.metrics.MeanMetricWrapper(masked_mse, name="mse")])
    while ctx.time_left() > 10:
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)  # loss = MSE + the penalties on weights
        ctx.step(len(x), float(logs["mse"]))
    pool.terminate()

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images])
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        tiled = np.tile(x, (PASSES_PER_CALL, 1, 1, 1))
        total = np.zeros((BATCH, 30), np.float64)
        for _ in range(PREDICT_PASSES // PASSES_PER_CALL):
            total += np.asarray(model.predict_on_batch(tiled)).reshape(PASSES_PER_CALL, BATCH, 30).sum(0)
        return (total / PREDICT_PASSES)[:n]

    return {"predict": predict, "model": model}
