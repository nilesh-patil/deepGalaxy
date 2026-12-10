"""Rung: the EMA rung (757b135acb2a, 0.1749) with stochastic depth switched on in ConvNeXtTiny.

One named step: keras.applications builds ConvNeXtTiny with drop_path_rate = 0. Each residual
block then ends in a linear Activation named '<block>_identity'. The ConvNeXt fine-tuning
recipes, and the 2025 baselines of this collection ("stochastic depth, values per the original
papers"), train with stochastic depth instead. This rung puts it back. The rate of block i of
the 18 rises linearly from 0 to DROP_PATH = 0.1, which is the ConvNeXt-T value. During training,
a dropped block passes only its shortcut for that sample. The kept branch is scaled by 1/keep.
At prediction time every block is on.

How it is done: keras.models.clone_model rebuilds the pretrained backbone graph. Every layer is
reused as it is, so the ImageNet weights are shared, not copied. The only change is that each
'_identity' layer is replaced by a DropPath layer. If that clone fails, the ConvNeXt builder of
keras.applications is called directly with drop_path_rate set, as a fallback. That gives the
same network with the same weight set.

Everything else is unchanged from 757b135acb2a:
  * the 50 % central crop, decoded at full resolution and resized to 160 px;
  * full rotations, flips, shift and scale jitter;
  * masked MSE with sigmoid outputs;
  * AdamW with the wall-clock cosine schedule;
  * the EMA of the weights from half-way through the run;
  * the 8-view dihedral test-time average.
Stochastic depth acts as a regulariser, and it should matter more in the 7200 s final run,
which sees about 6x more epochs.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop_path rising linearly to 0.1 over the 18 ConvNeXt blocks) on the best ConvNeXtTiny 160 px tight-crop rung with EMA weights"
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
DROP_PATH = 0.1         # stochastic-depth rate of the last block (linear from 0 over the blocks)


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


def _backbone_with_drop_path():
    """Pretrained ConvNeXtTiny whose residual branches are dropped per sample during training."""
    import keras
    from keras import ops

    class DropPath(keras.layers.Layer):
        def __init__(self, rate, seed=None, **kwargs):
            super().__init__(**kwargs)
            self.rate = float(rate)
            self.seed_generator = keras.random.SeedGenerator(seed)

        def call(self, x, training=None):
            if not training or self.rate <= 0.0:
                return x
            keep = 1.0 - self.rate
            shape = (ops.shape(x)[0],) + (1,) * (len(x.shape) - 1)
            r = keras.random.uniform(shape, seed=self.seed_generator, dtype="float32")
            mask = ops.cast(ops.floor(keep + r), x.dtype)
            return x * mask / ops.cast(keep, x.dtype)

        def compute_output_shape(self, input_shape):
            return input_shape

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    try:
        ids = [l for l in backbone.layers
               if isinstance(l, keras.layers.Activation) and l.name.endswith("_identity")]
        if len(ids) != 18:
            raise RuntimeError(f"expected 18 residual identity layers, found {len(ids)}")
        rates = {l.name: DROP_PATH * i / (len(ids) - 1) for i, l in enumerate(ids)}

        def clone_fn(layer):
            if layer.name in rates:
                return DropPath(rates[layer.name], seed=len(rates) + ids.index(layer),
                                name=layer.name + "_drop_path")
            return layer

        bb = keras.models.clone_model(backbone, clone_function=clone_fn)
        n_dp = sum(isinstance(l, DropPath) for l in bb.layers)
        if n_dp != 18:
            raise RuntimeError(f"clone inserted {n_dp} drop-path layers")
        print(f"[drop_path] cloned ConvNeXtTiny with {n_dp} DropPath layers, max rate {DROP_PATH}")
        return bb
    except Exception as e:  # fall back to the builder with drop_path_rate
        print(f"[drop_path] clone failed ({e!r}); using the ConvNeXt builder with drop_path_rate")
        from keras.src.applications.convnext import ConvNeXt

        return ConvNeXt(depths=[3, 3, 9, 3], projection_dims=[96, 192, 384, 768],
                        drop_path_rate=DROP_PATH, default_size=224, name="convnext_tiny",
                        include_preprocessing=True, include_top=False, weights="imagenet",
                        input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")


def build_model(answer_means):
    import keras

    backbone = _backbone_with_drop_path()
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_votes_droppath_ema")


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
