"""Rung: the best rung (757b135acb2a, ConvNeXtTiny + EMA) with rotation test-time augmentation.

One named step, at test time only. The best rung averages 8 dihedral views of each galaxy:
4 rotations by 90 degrees, each with and without a flip. Training, however, uses rotations by
ANY angle. The galaxy-morphology literature averages over random rotations at test time.

This rung keeps training exactly as before: ConvNeXtTiny, tight 50 % crop at 160 px, masked
MSE, AdamW with the wall-clock cosine schedule, and the EMA of the weights. At prediction it
averages 32 views: the crop is rotated by 0, 22.5, 45 and 67.5 degrees, and each of those
gets the 8 dihedral views. That makes 16 rotation angles 22.5 degrees apart, each with and
without a flip.

The rotated views are made like the training images. A square of side ~1.42 x the crop is
cut around the centre and rotated (bilinear), and the inner crop is resized to 160 px, so
no blank corners reach the network. Each base angle's 8 views form one fixed batch of 512,
so the prediction step is compiled once. About 12 s per 300 images.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "32-view test-time average (16 rotation angles 22.5 deg apart x flip) instead of the 8 dihedral views, on the best ConvNeXtTiny 160 px tight-crop EMA rung"
CATEGORY = "data"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 1.5e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.50
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 60
EMA_START = 0.5
EMA_WINDOW = 0.10
EMA_EVERY = 4
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)   # each further multiplied by the 8 dihedral views


def _rotated_crop(img, cx, cy, side, angle):
    """Cut a square around (cx, cy), rotate it by `angle`, resize the inner `side` crop to INPUT_PX."""
    from PIL import Image

    outer = int(math.ceil(side * 1.415)) + 4
    ox0 = int(round(cx - outer / 2.0))
    oy0 = int(round(cy - outer / 2.0))
    patch = img.crop((ox0, oy0, ox0 + outer, oy0 + outer))
    patch = patch.rotate(float(angle), resample=Image.BILINEAR)
    pcx, pcy = cx - ox0, cy - oy0
    half = side / 2.0
    return patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                        box=(pcx - half, pcy - half, pcx + half, pcy + half))


def preprocess(img, train, rng=None):
    """PIL image (decoded at full size) -> (INPUT_PX, INPUT_PX, 3) uint8 (training path)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s
    cx = cy = s / 2.0
    side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
    cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    out = _rotated_crop(img, cx, cy, side, float(rng.uniform(0.0, 360.0)))
    x = np.asarray(out, dtype=np.uint8)
    if rng.integers(0, 2):
        x = x[:, ::-1]
    if rng.integers(0, 2):
        x = x[::-1]
    return np.ascontiguousarray(x)


def preprocess_views(img):
    """PIL image -> (len(TTA_ANGLES), INPUT_PX, INPUT_PX, 3) uint8, the centred crop at each base angle."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s
    c = s / 2.0
    views = []
    for a in TTA_ANGLES:
        if a == 0.0:
            half = side / 2.0
            out = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                             box=(c - half, c - half, c + half, c + half))
        else:
            out = _rotated_crop(img, c, c, side, a)
        views.append(np.asarray(out, dtype=np.uint8))
    return np.stack(views)


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=32):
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
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def build_model(answer_means):
    import keras

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_votes_ema_rot_tta")


def _dihedral(x):
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        views.append(r)
        views.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(views, axis=0))


def train(ctx):
    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=masked_mse)

    @jax.jit
    def ema_update(ema, params, decay):
        return [e * decay + (1.0 - decay) * p.astype(jnp.float32) for e, p in zip(ema, params)]

    tvars = model.trainable_variables
    ema = None
    decay = 0.99
    step = 0
    rate_mark = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        step += 1
        ctx.step(len(x), float(logs["loss"]))

        if step == 20:
            rate_mark = (ctx.time_left(), step)
        if frac >= EMA_START and step % EMA_EVERY == 0:
            if ema is None:
                total_steps = None
                if rate_mark is not None:
                    dt = rate_mark[0] - ctx.time_left()
                    if dt > 1.0:
                        rate = (step - rate_mark[1]) / dt
                        total_steps = rate * t_avail
                if total_steps is None:
                    total_steps = 2.0 * step
                decay = 1.0 - EMA_EVERY / max(EMA_WINDOW * total_steps, 10.0 * EMA_EVERY)
                decay = float(min(max(decay, 0.9), 0.9999))
                ema = [jnp.array(v.value, dtype=jnp.float32) for v in tvars]
            else:
                ema = ema_update(ema, [v.value for v in tvars], jnp.float32(decay))
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        v = np.stack([preprocess_views(im) for im in images])          # (n, A, H, W, 3)
        n = len(v)
        if n < BATCH:
            v = np.concatenate([v, np.zeros((BATCH - n,) + v.shape[1:], np.uint8)])
        total = np.zeros((BATCH, 30), np.float64)
        for a in range(len(TTA_ANGLES)):
            x = _dihedral(v[:, a].astype(np.float32))                    # (8 * BATCH, H, W, 3)
            p = np.asarray(model.predict_on_batch(x), np.float64).reshape(8, BATCH, 30)
            total += p.sum(0)
        p = total / (8.0 * len(TTA_ANGLES))
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
