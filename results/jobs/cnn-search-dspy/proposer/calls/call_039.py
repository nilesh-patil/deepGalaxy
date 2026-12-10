"""Rung: the EMA rung (757b135acb2a) with stochastic depth switched on in ConvNeXtTiny.

One named step: everything else is unchanged: ConvNeXtTiny pretrained on ImageNet, the tight
50 % crop decoded at full resolution and resized to 160 px, full rotations, flips and crop
jitter, masked MSE with sigmoid outputs, AdamW with the wall-clock cosine schedule, the EMA of
the weights used for prediction, and the 8-view dihedral test-time average. The only change is
that the residual branches of the ConvNeXt blocks are dropped at random during training
(stochastic depth / drop path). The rate grows linearly from 0 in the first block to
DROP_PATH = 0.1 in the last block, which is the value of the original ConvNeXt-T recipe. The
2025 paper of this collection trains its baselines with "stochastic depth (values per the
original papers)", so this rung brings the fine-tuning recipe closer to theirs.

Why it may help: the targets are noisy vote fractions and the model sees each galaxy several
times in a 1200 s rung and about thirty times in a 7200 s final run, so a regulariser that
needs no extra compute and is off at prediction time should reduce variance on held-out
galaxies. Stochastic depth is not active in predict_on_batch (training=False).

How it is built: keras.applications.ConvNeXtTiny does not expose drop_path_rate, so the same
network is built with the ConvNeXt constructor of keras (depths 3/3/9/3, widths
96/192/384/768, layer scale 1e-6, drop_path_rate=0.1, no weights), and the ImageNet weights are
copied into it from a ConvNeXtTiny built with weights='imagenet'. Stochastic-depth layers have
no weights, so the two weight lists line up exactly; the copy checks every shape (and falls
back to matching layers by name), and stops with an error rather than train a network that did
not receive its pretrained weights.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop_path rate 0.1, linear over blocks, as in the ConvNeXt-T recipe) on the EMA ConvNeXtTiny 160 px tight-crop rung"
CATEGORY = "architecture"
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
EMA_START = 0.5         # fraction of the run after which the average is kept
EMA_WINDOW = 0.10       # the average spans about this fraction of all optimiser steps
EMA_EVERY = 4           # update the average every this many steps
DROP_PATH = 0.1         # stochastic depth rate of the last block (linear from 0)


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


def _convnext_ctor():
    try:
        from keras.src.applications import convnext as cnx
        return cnx.ConvNeXt
    except Exception:
        import keras
        return keras.applications.convnext.ConvNeXt


def _build_backbone_with_drop_path():
    """ConvNeXtTiny with stochastic depth, carrying the ImageNet ConvNeXtTiny weights."""
    import keras

    pre = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)

    ctor = _convnext_ctor()
    common = dict(depths=[3, 3, 9, 3], projection_dims=[96, 192, 384, 768],
                  drop_path_rate=DROP_PATH, layer_scale_init_value=1e-6, default_size=224,
                  include_preprocessing=True, include_top=False, weights=None,
                  input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    try:
        net = ctor(name="convnext_tiny", **common)
    except TypeError:
        net = ctor(model_name="convnext_tiny", **common)

    src = pre.get_weights()
    dst = net.get_weights()
    if len(src) == len(dst) and all(a.shape == b.shape for a, b in zip(src, dst)):
        net.set_weights(src)
    else:
        by_name = {l.name: l for l in pre.layers}
        copied = 0
        for layer in net.layers:
            w = layer.get_weights()
            if not w:
                continue
            other = by_name.get(layer.name)
            if other is None:
                raise RuntimeError("no pretrained layer for " + layer.name)
            ow = other.get_weights()
            if len(ow) != len(w) or any(a.shape != b.shape for a, b in zip(ow, w)):
                raise RuntimeError("shape mismatch at " + layer.name)
            layer.set_weights(ow)
            copied += 1
        if copied == 0:
            raise RuntimeError("no pretrained weights copied")

    n_sd = sum(1 for l in net.layers if "stochastic" in type(l).__name__.lower())
    if n_sd == 0:
        raise RuntimeError("stochastic depth layers not found")
    del pre
    return net


def build_model(answer_means):
    import keras

    backbone = _build_backbone_with_drop_path()
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_votes_ema_droppath")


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
    rate_mark = None      # (time_left, step) after the first compiled steps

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
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
