"""Rung 2 of the ladder: a residual network done properly, trained from scratch.

The step from rungs 0/1 is the architecture and the training recipe that comes with it. Everything
the later rungs will change one at a time stays as the 2018 rungs have it: no pretrained weights,
mean squared error on vote fractions with one sigmoid per answer, and unasked questions masked out.

What is new:
* Network: keras.applications.ResNet50 with random initial weights. It uses global average pooling
  and a 30-unit sigmoid head (float32). There is no dropout, so a single pass is made at prediction
  time instead of 50 dropout passes.
* Input: 128 px, taken from the central 304 px of the 424 px image. The image is decoded at half
  size through PIL draft mode, so a loader process spends about 2 ms per image. Raw RGB is scaled to
  [-1, 1]; there is no histogram equalisation.
* Augmentation (training only): a random flip, a random rotation over the full 0-360 degrees,
  +-8 % scale jitter and +-8 px centre jitter. All of it is done with PIL in the loader processes.
* Optimiser: AdamW, peak learning rate 1e-3, weight decay 0.05 (none on norms and biases), batch 128,
  mixed_float16. The learning rate warms up linearly for 3 % of the time budget, then follows a
  cosine decay to zero. The schedule runs on the wall clock, so it fits any ctx.train_seconds, and
  the decay also lets the batch-norm running averages catch up with the weights.
"""

import math
import multiprocessing
import os
import time
from collections import deque

import numpy as np
from PIL import Image

IDEA = "rung 2: ResNet50 from scratch done properly (128 px from the central 304 px, full-circle rotation/flip/scale jitter, AdamW + warmup/cosine over the time budget, batch 128, mixed precision), still masked MSE and no pretraining"
CATEGORY = "architecture"
FAMILY = "resnet-densenet"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions (unasked cells masked), one sigmoid per answer"

BATCH = 128
PREDICT_BATCH = 64
PEAK_LR = 1e-3
WEIGHT_DECAY = 0.05
WARMUP = 0.03          # fraction of the training time spent warming up
CROP_FRAC = 304 / 424  # side of the central crop, as a fraction of the image side
WORKERS = 7            # loader processes
DRAFT_PX = 212         # jpeg decoded at half size
SAFETY_S = 15          # seconds left on the clock when training stops


def preprocess(img, train, rng=None):
    """Half-size decode -> (flip, rotation, scale/centre jitter) -> central crop resized to INPUT_PX, uint8."""
    img.draft("RGB", (DRAFT_PX, DRAFT_PX))
    img = img.convert("RGB")
    w, h = img.size
    size = CROP_FRAC * w
    cx, cy = w / 2.0, h / 2.0
    if train:
        if rng.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        img = img.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.Resampling.BILINEAR)
        size *= float(rng.uniform(0.92, 1.08))
        jitter = 8.0 * w / 424.0
        cx += float(rng.uniform(-jitter, jitter))
        cy += float(rng.uniform(-jitter, jitter))
    box = (cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)
    img = img.resize((INPUT_PX, INPUT_PX), Image.Resampling.BILINEAR, box=box)
    return np.asarray(img, dtype=np.uint8)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=16):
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

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def build_model():
    import keras
    from keras import layers

    inp = keras.Input((INPUT_PX, INPUT_PX, 3), name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(inp)
    base = keras.applications.ResNet50(include_top=False, weights=None,
                                       input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    x = base(x)
    out = layers.Dense(30, activation="sigmoid", dtype="float32", name="answers")(x)
    return keras.Model(inp, out, name="resnet50_votes")


def lr_at(frac):
    frac = min(max(frac, 0.0), 1.0)
    if frac < WARMUP:
        return PEAK_LR * max(frac / WARMUP, 0.01)
    t = (frac - WARMUP) / (1.0 - WARMUP)
    return PEAK_LR * 0.5 * (1.0 + math.cos(math.pi * t))


def train(ctx):
    split = ctx.train_split()
    # start the loaders first so they spin up while the model is built and compiled
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model()
    opt = keras.optimizers.AdamW(learning_rate=lr_at(0.0), weight_decay=WEIGHT_DECAY)
    opt.exclude_from_weight_decay(var_names=["gamma", "beta", "bias"])
    model.compile(optimizer=opt, loss=masked_mse)

    budget = max(ctx.time_left() - SAFETY_S, 1.0)
    t0 = time.time()
    while ctx.time_left() > SAFETY_S:
        opt.learning_rate = lr_at((time.time() - t0) / budget)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < PREDICT_BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(x), dtype=np.float32)[:n]
        return np.clip(p, 0.0, 1.0)

    return {"predict": predict, "model": model}
