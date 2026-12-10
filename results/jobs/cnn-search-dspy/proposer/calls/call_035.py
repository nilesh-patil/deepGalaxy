"""Rung: stochastic depth (drop path 0.1) on ConvNeXtTiny, otherwise the best tight-crop rung.

One named step from 3069516940b1 (validation RMSE 0.1751): residual branches of the ConvNeXt
blocks are randomly dropped during training (stochastic depth, rate rising linearly from 0 to
0.1 over the 18 blocks, as in the ConvNeXt paper). The 2025 paper of this collection trains its
baselines "with stochastic depth (values per the original papers)"; for ConvNeXt-T that value is
0.1. Rung 3069516940b1 fine-tuned with no stochastic depth at all, because ConvNeXtTiny in
keras.applications builds identity layers instead of drop-path layers when the rate is 0.

How the network is built: keras.applications.convnext.ConvNeXt is called with the ConvNeXt-T
layout (depths 3/3/9/3, widths 96/192/384/768) and drop_path_rate=0.1, without weights. Then the
ImageNet weights of keras.applications ConvNeXtTiny (weights='imagenet') are copied in tensor by
tensor. The drop-path layers hold no weights, so both models have the same weight list; every
shape is checked, and a mismatch stops the run instead of silently dropping the step. At
prediction time stochastic depth is off (it is an identity at inference).

Why it may help: training sees each galaxy only ~5 times in 20 minutes and ~30 times in the
2-hour final run. The training loss of the best rung keeps falling well below the validation
error, so a regulariser that is standard for this backbone should cut variance, and more so in
the long run. Cost per step is about the same.

Everything else is unchanged: the 50 % central crop decoded at full resolution and resized to
160 px, full rotations, flips and crop jitter in 7 spawn loader processes, head LayerNorm ->
dropout 0.2 -> 30 sigmoids initialised at the mean vote fractions, masked MSE, AdamW (peak
1.5e-4, weight decay 0.05) with a wall-clock warm-up and cosine, mixed_float16, and the 8-view
dihedral test-time average.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop path rate 0.1, linear over blocks, as in the ConvNeXt paper) added to the ImageNet ConvNeXtTiny of the best 160 px tight-crop rung; everything else unchanged"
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


def build_backbone():
    """ConvNeXt-T with drop path DROP_PATH, carrying the ImageNet ConvNeXtTiny weights."""
    import keras
    from keras.applications import convnext as cnx

    common = dict(depths=[3, 3, 9, 3], projection_dims=[96, 192, 384, 768],
                  drop_path_rate=DROP_PATH, layer_scale_init_value=1e-6, default_size=224,
                  include_preprocessing=True, include_top=False, weights=None,
                  input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    try:
        dp = cnx.ConvNeXt(name="convnext_tiny_dp", **common)
    except TypeError:
        dp = cnx.ConvNeXt(model_name="convnext_tiny_dp", **common)

    ref = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    src = ref.get_weights()
    dst = dp.get_weights()
    if len(src) != len(dst) or any(a.shape != b.shape for a, b in zip(src, dst)):
        raise RuntimeError("drop-path ConvNeXt-T does not match the ImageNet ConvNeXtTiny weight list")
    dp.set_weights(src)
    n_sd = sum(1 for l in dp.layers if "stochastic" in type(l).__name__.lower()
               or "stochastic_depth" in l.name)
    if n_sd == 0:
        raise RuntimeError("no stochastic depth layers were built")
    del ref, src, dst
    return dp


def build_model(answer_means):
    import keras

    backbone = build_backbone()
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_dp_votes")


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
