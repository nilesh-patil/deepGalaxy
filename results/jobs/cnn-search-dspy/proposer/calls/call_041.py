"""Rung 2 of the ladder: the rung-0 recipe with the 2018 plain convnet replaced by an
ImageNet-pretrained ConvNeXtTiny.

What is kept from rung 0 (34583a1e21f7), unchanged:
* the 2018 image pipeline in 7 spawn loader processes: central 250 px crop, resize to 75 px,
  adaptive histogram equalisation, random flips and a 0-45 degree rotation;
* the loss: mean squared error over the answers of questions that were asked (NaN targets masked);
* batch 64, 30 sigmoid outputs, float32 throughout.

The one step: the network. keras.applications.ConvNeXtTiny with weights="imagenet",
include_top=False, global average pooling, then one float32 Dense(30, sigmoid). The equalised
image is in 0..1, so a Rescaling(255) in front feeds the 0..255 range that the built-in ConvNeXt
preprocessing (ImageNet mean/std) expects. At 75 px the stages run at 18, 9, 4 and 2 px.

What has to change with the backbone (it is part of fine-tuning a pretrained encoder, not a
separate idea):
* Adam 1e-3 would wreck the pretrained weights, so the optimiser is AdamW (weight decay 0.05)
  with a peak learning rate of 2e-4, a linear warm-up over the first 5% of the training time and
  a cosine decay to zero at the stop time. The schedule is measured in wall-clock time from the
  end of the first (compiled) step, so it works for the 240 s trial, the 1200 s rung and the
  7200 s final run.
* The 2018 dropout layers and the L1/L2 weight penalties belong to the old network and are gone;
  the prediction is therefore one deterministic pass (no dropout averaging, no test-time
  augmentation: that is a later rung).

Training stops 60 s before the budget ends and the prediction step is compiled on the padded
batch shape before train() returns.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np
from skimage.exposure import equalize_adapthist
from skimage.transform import resize, rotate

IDEA = "rung 0 recipe (75 px 2018 pipeline, masked MSE) with the plain convnet swapped for ImageNet-pretrained ConvNeXtTiny, fine-tuned with AdamW 2e-4, warm-up + cosine"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny imagenet weights"
INPUT_PX = 75
LOSS = "mean squared error on the vote fractions of asked questions"

BATCH = 64
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.05
STOP_MARGIN = 60       # seconds left when training stops (prediction compile + return)
SPREAD = 125           # half-width of the central crop taken from the 424 px image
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


def build_model(n_outputs=30):
    import keras
    from keras import layers

    inp = layers.Input(shape=(INPUT_PX, INPUT_PX, 3), name="image")
    x = layers.Rescaling(255.0)(inp)  # pipeline gives 0..1; ConvNeXt's own preprocessing expects 0..255
    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    x = backbone(x)
    out = layers.Dense(n_outputs, activation="sigmoid", dtype="float32", name="output-layer")(x)
    return keras.Model(inp, out, name="convnext_tiny_75")


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def train(ctx):
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    import keras

    keras.utils.set_random_seed(0)
    model = build_model()
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    model.compile(optimizer=opt, loss=masked_mse)

    span = None
    while ctx.time_left() > STOP_MARGIN:
        if span is not None:
            frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / span, 0.0), 1.0)
            warm = min(1.0, (frac + 1e-3) / WARMUP_FRAC)
            lr = PEAK_LR * warm * 0.5 * (1.0 + math.cos(math.pi * frac))
            model.optimizer.learning_rate = max(lr, 1e-7)
        x, y = next(feed)
        logs = model.train_on_batch(x, y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
        if span is None:  # schedule starts once the first (compiled) step is done
            span = max(ctx.time_left() - STOP_MARGIN, 1.0)
    pool.terminate()

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images])
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        return np.clip(out[:n], 0.0, 1.0)

    model.predict_on_batch(np.zeros((BATCH, INPUT_PX, INPUT_PX, 3), np.float32))  # compile now
    return {"predict": predict, "model": model}
