"""Rung: an ImageNet-pretrained ConvNeXt-Tiny in place of the 2018 plain convnet.

The step this file makes, compared with rung 0 (cnn/rungs/convnet.py):
the network is now keras.applications.ConvNeXtTiny with its ImageNet weights, fine-tuned end to end.
It has global average pooling, a LayerNorm and 30 sigmoid outputs. The output biases start at the
logits of the mean training vote fractions.

The loss is unchanged: mean squared error on the vote fractions of the questions that were asked,
with unasked (NaN) cells masked out. The prediction is a single deterministic pass, with no
test-time augmentation. TTA, the vote-count loss and a larger input are left for later rungs, so
each one can be measured on its own.

Some changes are not the step being measured. They are needed so that a network this size can be
fed and trained properly within the time budget:
* The input pipeline is a fast PIL pipeline instead of the 2018 skimage one, which is limited to
  about 300 images/s and would starve the network. The jpeg is decoded at half size in draft mode
  (212 px). It gets a random rotation over the full circle plus a random flip, then a central
  160 px crop, which covers the central 320 px of the original. There is no histogram
  equalisation; ImageNet weights expect natural colour statistics.
* AdamW (peak 1e-4, weight decay 0.05, none on biases or norms), with a linear warm-up and a
  cosine decay. Both are written in terms of the remaining wall-clock time. Mixed float16, batch 64.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np
from PIL import Image

IDEA = "ImageNet-pretrained ConvNeXt-Tiny at 160 px replaces the 2018 convnet; masked MSE kept, fast PIL loader, AdamW + time-based cosine"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny weights='imagenet'"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (unasked questions masked out)"

BATCH = 64
PEAK_LR = 1e-4
WEIGHT_DECAY = 0.05
WARMUP_FRACTION = 0.03
WORKERS = 7
DRAFT = 212            # jpeg decoded at half size (424 / 2)
MARGIN = 20            # seconds of budget left when the training loop stops
N_OUT = 30


def load_image(img, rng=None):
    """Half-size decode -> (random rotation + flip) -> central INPUT_PX crop, as uint8 HxWx3."""
    img.draft("RGB", (DRAFT, DRAFT))
    img = img.convert("RGB")
    if img.size != (DRAFT, DRAFT):
        img = img.resize((DRAFT, DRAFT), Image.Resampling.BILINEAR)
    if rng is not None:
        img = img.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.Resampling.BILINEAR)
        if rng.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    c = DRAFT // 2
    h = INPUT_PX // 2
    img = img.crop((c - h, c - h, c + h, c + h))
    return np.asarray(img, dtype=np.uint8)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([load_image(_SPLIT.image(int(i)), rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=32):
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


def build_model(answer_means):
    import keras

    keras.mixed_precision.set_global_policy("mixed_float16")
    base = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    inp = keras.Input((INPUT_PX, INPUT_PX, 3), name="image")   # raw 0..255; ConvNeXt normalises inside
    x = base(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, name="head_norm")(x)
    m = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    out = keras.layers.Dense(
        N_OUT, activation="sigmoid", dtype="float32", name="fractions",
        kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.01),
        bias_initializer=keras.initializers.Constant(np.log(m / (1 - m)).astype(np.float32)))(x)
    return keras.Model(inp, out, name="convnext_tiny_gz")


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    model = build_model(ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=opt, loss=masked_mse)

    total = max(ctx.time_left() - MARGIN, 1.0)

    def lr_at(progress):
        progress = min(max(progress, 0.0), 1.0)
        warm = min(1.0, (progress + 1e-3) / WARMUP_FRACTION)
        return PEAK_LR * warm * 0.5 * (1.0 + math.cos(math.pi * progress))

    while ctx.time_left() > MARGIN:
        progress = 1.0 - (ctx.time_left() - MARGIN) / total
        model.optimizer.learning_rate = float(lr_at(progress))
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        x = np.stack([load_image(im, None) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n]
        return np.clip(out, 0.0, 1.0)

    return {"predict": predict, "model": model}
