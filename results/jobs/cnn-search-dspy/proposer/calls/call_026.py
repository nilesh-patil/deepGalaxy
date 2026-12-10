"""Rung 2 of the ladder: the backbone step alone. The 2018 plain convnet is replaced by an
ImageNet-pretrained ConvNeXtTiny (keras.applications, weights="imagenet"). The image pipeline,
input size and loss stay as in rung 0.

What is kept from rung 0 (candidate 34583a1e21f7):
* The 2018 image pipeline in 7 spawn loader processes: central 250 px crop, resize to 75 px,
  adaptive histogram equalisation, random flips and a 0-45 degree rotation with reflected edges.
* Mean squared error over the answers of questions that were asked, with sigmoid outputs.
* Batch 64, train_on_batch in a time-bounded loop.

What changes, because a pretrained encoder has to be fine-tuned rather than trained from scratch:
* Network: ConvNeXtTiny (ImageNet weights, include_preprocessing on, so the [0, 1] pipeline
  output is scaled by 255 in front of it), global average pooling, one Dense layer of 30 sigmoid
  outputs in float32. The output biases start at the logit of the mean training vote fraction
  of each answer, so the first steps begin from the mean predictor. At 75 px the stem leaves an
  18x18 map and the last stage a 2x2 map.
* Optimiser: AdamW with weight decay 0.05 and clipnorm 1.0. The peak learning rate is 2e-4,
  instead of the 2018 Adam 1e-3, which would wreck the pretrained weights. There is a linear
  warm-up over the first 3% of the budget, then a cosine decay to zero at the end. Both are set
  from ctx.train_seconds and ctx.time_left(), so the same file works for 240 s, 1200 s and 7200 s.
* The 2018 L1/L2 weight penalties and the dropout layers are gone (ConvNeXt has none). The
  prediction is therefore one deterministic pass instead of the mean of 50 dropout passes.
* float32 throughout. The 2018 loader delivers about 300 images/s, and ConvNeXtTiny at 75 px
  is faster than that, so mixed precision would buy nothing here.

The point of the rung is to separate what the backbone gives from what a better pipeline gives
(a larger input, a tight full-resolution crop, a faster loader). Those come as later steps.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np
from skimage.exposure import equalize_adapthist
from skimage.transform import resize, rotate

IDEA = "rung 2: swap the 2018 plain convnet for ImageNet-pretrained ConvNeXtTiny on the unchanged 2018 pipeline (75 px, CLAHE, masked MSE), AdamW fine-tuning with warm-up and cosine"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny imagenet"
INPUT_PX = 75
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_FRACTION = 0.03
STOP_MARGIN = 45.0     # seconds kept free for the predict warm-up and the return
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


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def build_model(answer_means):
    import keras
    from keras import layers

    means = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias0 = np.log(means / (1 - means)).astype(np.float32)

    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3), name="image")
    x = layers.Rescaling(255.0)(inp)  # the pipeline gives [0, 1]; the backbone's own preprocessing expects 0..255
    base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet",
                                           input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    x = base(x)
    out = layers.Dense(30, activation="sigmoid", dtype="float32",
                       bias_initializer=keras.initializers.Constant(bias0), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_75")


def lr_at(ctx):
    total = float(ctx.train_seconds)
    elapsed = total - ctx.time_left()
    usable = max(total - STOP_MARGIN, 1.0)
    frac = min(max(elapsed / usable, 0.0), 1.0)
    if frac < WARMUP_FRACTION:
        return PEAK_LR * max(frac / WARMUP_FRACTION, 0.02)
    t = (frac - WARMUP_FRACTION) / (1.0 - WARMUP_FRACTION)
    return PEAK_LR * 0.5 * (1.0 + math.cos(math.pi * t))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    model = build_model(ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.02, weight_decay=WEIGHT_DECAY, clipnorm=1.0)
    model.compile(optimizer=opt, loss=masked_mse)

    while ctx.time_left() > STOP_MARGIN:
        x, y = next(feed)
        opt.learning_rate = lr_at(ctx)
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images])
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        out = np.asarray(model.predict_on_batch(x[:BATCH]), dtype=np.float64)
        return np.clip(out[:n], 0.0, 1.0)

    # compile the prediction step before returning
    model.predict_on_batch(np.zeros((BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    return {"predict": predict, "model": model}
