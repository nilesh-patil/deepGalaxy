"""Rung: stochastic depth on the ConvNeXtTiny tight-crop rung.

One named step from 3069516940b1 (ConvNeXtTiny, 160 px, tight 50 % central crop at full
resolution, masked MSE, AdamW with a wall-clock cosine, 8-view dihedral TTA; RMSE 0.1751):
the backbone is fine-tuned with stochastic depth (drop path). This is the regulariser the
ConvNeXt recipe uses and the one the 2025 baselines of this data collection list ("stochastic
depth, values per the original papers"). The rate grows linearly from 0 at the first block to
0.1 at the last block. That is the value of the ConvNeXt paper for the Tiny model when
fine-tuning. At prediction every block is kept, so predict is unchanged.

Why this could help: the final run of the best file trains for 7200 s, about 30 epochs of this
data set. The network then sees each galaxy many times, and regularisation that keeps
fine-tuning from memorising starts to count. In the 1200 s rung (about 5 epochs) the extra
noise should cost little, because the training loss (0.0298) is already close to the
validation MSE (0.0307).

How it is built: keras.applications.ConvNeXtTiny has no drop-path argument. So the Tiny
network (depths 3/3/9/3, widths 96/192/384/768, layer scale 1e-6) is built a second time with
the generic keras.applications.convnext.ConvNeXt builder and drop_path_rate=0.1. The
pretrained ImageNet weights of ConvNeXtTiny are then copied into it one tensor at a time.
Drop-path layers hold no weights, so the two weight lists line up. The file checks every shape,
and checks that the drop-path layers are present.

Everything else is copied verbatim: loader, crop geometry, head, loss, optimiser, schedule
and TTA.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop_path linear to 0.1) on the ImageNet ConvNeXtTiny tight-crop 160 px rung; everything else unchanged"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 1.5e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.50        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.02       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
WORKERS = 7
STOP_MARGIN = 60
DROP_PATH = 0.1


def preprocess(img, train, rng=None):
    """PIL image (decoded at full size) -> (INPUT_PX, INPUT_PX, 3) uint8."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s
    cx = cy = s / 2.0
    if train:
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        outer = int(math.ceil(side * 1.415)) + 4
        ox0 = int(round(cx - outer / 2.0))
        oy0 = int(round(cy - outer / 2.0))
        patch = img.crop((ox0, oy0, ox0 + outer, oy0 + outer))
        patch = patch.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
        pcx, pcy = cx - ox0, cy - oy0
        half = side / 2.0
        out = patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                           box=(pcx - half, pcy - half, pcx + half, pcy + half))
    else:
        half = side / 2.0
        out = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                         box=(cx - half, cy - half, cx + half, cy + half))
    x = np.asarray(out, dtype=np.uint8)
    if train:
        if rng.integers(0, 2):
            x = x[:, ::-1]
        if rng.integers(0, 2):
            x = x[::-1]
    return np.ascontiguousarray(x)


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


def convnext_tiny_drop_path(rate):
    """ConvNeXtTiny with stochastic depth, carrying the ImageNet weights of keras.applications."""
    import inspect

    import keras
    from keras.applications import convnext

    pre = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)

    params = inspect.signature(convnext.ConvNeXt).parameters
    kw = dict(depths=[3, 3, 9, 3], projection_dims=[96, 192, 384, 768],
              drop_path_rate=rate, layer_scale_init_value=1e-6, default_size=224,
              include_top=False, include_preprocessing=True, weights=None,
              input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    kw = {k: v for k, v in kw.items() if k in params}
    for key in ("name", "model_name"):
        if key in params:
            kw[key] = "convnext_tiny"
    model = convnext.ConvNeXt(**kw)

    src, dst = pre.get_weights(), model.weights
    if len(src) != len(dst):
        raise RuntimeError(f"weight count mismatch {len(src)} vs {len(dst)}")
    for a, b in zip(src, dst):
        if tuple(a.shape) != tuple(b.shape):
            raise RuntimeError(f"weight shape mismatch {a.shape} vs {b.shape}")
    model.set_weights(src)
    n_sd = sum(1 for layer in model.layers if "stochastic" in type(layer).__name__.lower())
    if n_sd == 0:
        raise RuntimeError("no drop-path layers were built")
    print(f"ConvNeXtTiny with {n_sd} drop-path layers, max rate {rate}", flush=True)
    del pre
    return model


def build_model(answer_means):
    import keras

    backbone = convnext_tiny_drop_path(DROP_PATH)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_sd_votes")


def _dihedral(x):
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        views.append(r)
        views.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(views, axis=0))


def train(ctx):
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

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
