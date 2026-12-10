"""Rung 2: an ImageNet-pretrained modern convnet (EfficientNetV2B0) at 224 px, fed fast enough to train.

The step from rung 0 (the 2018 plain convnet, validation RMSE 0.2290): swap the backbone for an
ImageNet-pretrained EfficientNetV2B0. A larger backbone at a larger input only pays off if the CPU
can feed it, so the image pipeline is replaced too.

What is kept from rung 0:
* the loss: mean squared error on the vote fractions of the questions that were asked (NaN cells
  carry no loss), 30 sigmoid outputs;
* random rotation and flips for training;
* batch 64, a single model, the 30 outputs in the order of ctx.questions.

What changes:
* backbone: keras.applications.EfficientNetV2B0 with weights="imagenet", global average pooling,
  dropout 0.2 and a 30-unit sigmoid head (float32). Its built-in preprocessing expects 0..255.
* input: the central 300 px of the 424 px image (the literature uses about the central 316 px)
  resampled to 224 px, with no histogram equalisation. One PIL affine transform per image does the
  crop, the resize, a rotation by any angle, a random flip, a scale jitter of 0.9..1.05 and a shift
  of up to 8 px, all in uint8. That is far cheaper than the skimage resize / equalisation /
  rotation of 2018, which limited rung 0 to about 300 images/s.
* optimiser: AdamW (weight decay 0.05), linear warm-up over the first 3 % of the budget, then a
  cosine decay to zero at the end of the budget. The decay also lets the batch-norm running
  averages catch up with the weights. The schedule is written in terms of the time left, so it
  fits both the 1200 s and the 7200 s budget.
* mixed_float16.
* prediction: one deterministic central view, with dropout off. There is no dropout averaging and
  no test-time augmentation; test-time augmentation is left for a rung of its own.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np
from PIL import Image

IDEA = "rung 2: ImageNet-pretrained EfficientNetV2B0 at 224 px (central 300 px view, PIL affine rotate/flip/scale in uint8), AdamW + cosine-in-time, masked MSE kept from rung 0"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications EfficientNetV2B0 weights='imagenet'"
INPUT_PX = 224
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
CROP = 300            # side, in original pixels, of the central region the network sees
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
WORKERS = 7
AHEAD = 32
STOP_AT = 15.0        # seconds left on the clock when training stops


def view(img, rng=None):
    """Central CROP px region -> INPUT_PX px, uint8. With rng: random rotation, flip, scale and shift."""
    w, h = img.size
    cx, cy = w / 2.0, h / 2.0
    if rng is None:
        theta, scale, fx, dx, dy = 0.0, 1.0, 1.0, 0.0, 0.0
    else:
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        scale = float(rng.uniform(0.9, 1.05))
        fx = -1.0 if rng.random() < 0.5 else 1.0
        dx, dy = (float(v) for v in rng.uniform(-8.0, 8.0, 2))
    s = CROP * scale / INPUT_PX
    c, sn = math.cos(theta), math.sin(theta)
    a, b = s * fx * c, -s * sn
    d, e = s * fx * sn, s * c
    o = INPUT_PX / 2.0
    data = (a, b, cx + dx - a * o - b * o, d, e, cy + dy - d * o - e * o)
    out = img.transform((INPUT_PX, INPUT_PX), Image.Transform.AFFINE, data,
                        resample=Image.Resampling.BILINEAR)
    if out.mode != "RGB":
        out = out.convert("RGB")
    return np.asarray(out, dtype=np.uint8)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([view(_SPLIT.image(int(i)), rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=AHEAD):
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

    base = keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet",
                                               input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    x = layers.Dropout(0.2)(base.output)
    out = layers.Dense(30, activation="sigmoid", dtype="float32", name="vote_fractions")(x)
    return keras.Model(base.input, out, name="effnetv2b0_votes")


def lr_at(frac):
    if frac < WARMUP_FRAC:
        return PEAK_LR * (0.05 + 0.95 * frac / WARMUP_FRAC)
    p = min(1.0, (frac - WARMUP_FRAC) / (1.0 - WARMUP_FRAC))
    return PEAK_LR * 0.5 * (1.0 + math.cos(math.pi * p))


def train(ctx):
    split = ctx.train_split()
    # start the loaders first, so they spin up while keras is imported and the model is built
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model()
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.05, weight_decay=WEIGHT_DECAY)
    model.compile(optimizer=opt, loss=masked_mse)

    t_start_left = ctx.time_left()
    span = max(1.0, t_start_left - STOP_AT)
    while True:
        left = ctx.time_left()
        if left <= STOP_AT:
            break
        frac = min(1.0, max(0.0, (t_start_left - left) / span))
        opt.learning_rate = lr_at(frac)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        x = np.stack([view(im, None) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(x), dtype=np.float32)[:n]
        return np.clip(p, 0.0, 1.0)

    return {"predict": predict, "model": model}
