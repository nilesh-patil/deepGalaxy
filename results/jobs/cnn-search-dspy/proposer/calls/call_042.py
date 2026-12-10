"""Rung: the EMA rung (757b135acb2a) with stochastic depth switched on in its ConvNeXtTiny.

One named step: everything (ImageNet ConvNeXtTiny, tight 50 % crop decoded at full resolution
and resized to 160 px, full rotations and flips, masked MSE with sigmoid outputs, AdamW with the
wall-clock cosine schedule, EMA of the weights from half-way, 8-view dihedral TTA) is unchanged,
except that the residual blocks of the backbone use stochastic depth (drop path). This is part of
the original ConvNeXt recipe and of the 2025 baselines ("stochastic depth, values per the
original papers"). As in the ConvNeXt paper, the drop rate rises linearly over the 18 blocks from
0 to DROP_PATH (0.1, the ConvNeXt-T value). Each training example skips a random set of
residual branches, which regularises the network and averages many shallower sub-networks;
at prediction time every branch is used.

How it is built: keras.applications ConvNeXtTiny does not expose the drop path rate, so the same
network is built through the general ConvNeXt constructor of the convnext module with
drop_path_rate=DROP_PATH and no weights, and the ImageNet weights are copied over from a
ConvNeXtTiny(weights='imagenet') built beside it (the drop-path layers have no weights, so
the two weight lists match one to one; this is checked). The drop-path layer of the module draws
unseeded random numbers, which the JAX backend refuses inside a jitted step, so it is replaced
by an equivalent layer with its own SeedGenerator before the network is built.
"""

import inspect
import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop path rising linearly to 0.1 over the blocks, as in the ConvNeXt recipe) in the ImageNet ConvNeXtTiny, on the best EMA 160 px tight-crop rung"
CATEGORY = "engineering"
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
DROP_PATH = 0.1         # drop rate of the last residual block (linear from 0 over the blocks)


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


def _make_drop_path_class():
    import keras
    from keras import ops

    counter = {"n": 0}

    class SeededDropPath(keras.layers.Layer):
        """Per-example drop of a residual branch, with its own seed (safe inside a JAX jit)."""

        def __init__(self, drop_path_rate, **kwargs):
            super().__init__(**kwargs)
            self.drop_path_rate = float(drop_path_rate)
            counter["n"] += 1
            self.seed_gen = keras.random.SeedGenerator(1000 + counter["n"])

        def call(self, x, training=None):
            if not training or self.drop_path_rate <= 0.0:
                return x
            keep = 1.0 - self.drop_path_rate
            shape = (ops.shape(x)[0],) + (1,) * (len(x.shape) - 1)
            u = keras.random.uniform(shape, seed=self.seed_gen)
            mask = ops.cast(u < keep, x.dtype)
            return x * mask / ops.cast(keep, x.dtype)

        def get_config(self):
            cfg = super().get_config()
            cfg["drop_path_rate"] = self.drop_path_rate
            return cfg

    return SeededDropPath, counter


def _build_backbone():
    import keras
    import keras.src.applications.convnext as cnx

    SeededDropPath, counter = _make_drop_path_class()
    cnx.StochasticDepth = SeededDropPath

    sig = inspect.signature(cnx.ConvNeXt).parameters
    kw = dict(depths=[3, 3, 9, 3], projection_dims=[96, 192, 384, 768],
              drop_path_rate=DROP_PATH, layer_scale_init_value=1e-6, default_size=224,
              include_preprocessing=True, include_top=False, weights=None,
              input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    for key in ("name", "model_name"):
        if key in sig:
            kw[key] = "convnext_tiny"
            break
    kw = {k: v for k, v in kw.items() if k in sig}
    backbone = cnx.ConvNeXt(**kw)
    n_dp = sum(isinstance(l, SeededDropPath) for l in backbone.layers)
    if n_dp == 0:
        raise RuntimeError("no drop-path layers were built")

    pretrained = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    src, dst = pretrained.weights, backbone.weights
    if len(src) == len(dst) and all(tuple(a.shape) == tuple(b.shape) for a, b in zip(src, dst)):
        for a, b in zip(src, dst):
            b.assign(a.value)
    else:
        def key(v):
            return v.path.split("/", 1)[-1]
        by_path = {key(v): v for v in src}
        for b in dst:
            a = by_path.get(key(b))
            if a is None or tuple(a.shape) != tuple(b.shape):
                if b.trainable:
                    raise RuntimeError("pretrained weight not found for " + b.path)
                continue
            b.assign(a.value)
    del pretrained
    print("drop-path layers:", n_dp, flush=True)
    return backbone


def build_model(answer_means):
    import keras

    backbone = _build_backbone()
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
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
