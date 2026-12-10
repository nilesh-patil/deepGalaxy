"""Rung: the EMA rung (757b135acb2a) with stochastic depth (drop path) switched on in ConvNeXtTiny.

The one named step
------------------
Everything stays as in 757b135acb2a: ConvNeXtTiny with ImageNet weights, the tight 50 % crop
decoded at full resolution and resized to 160 px, masked MSE with sigmoid outputs, AdamW with
the wall-clock cosine schedule, the weight EMA used for prediction, and the 8-view dihedral TTA.
The only change is stochastic depth on the residual branches of the 18 ConvNeXt blocks.

Why
---
The 2025 paper of this collection trains its ConvNeXt, EfficientNetV2 and MaxViT baselines with
"stochastic depth (values per the original papers)". For ConvNeXt-T the original value is 0.1,
with the drop probability growing linearly from 0 at the first block to 0.1 at the last.
keras.applications.ConvNeXtTiny builds its blocks with a drop-path rate of 0. In that case each
residual branch ends in a linear Activation layer named "..._identity", which does nothing.
Training runs several epochs over noisy vote fractions (5 in a rung, about 30 in the 7200 s run),
so a regulariser that is standard for the backbone family should help it generalise, most of all
on the longer final run.

How
---
The pretrained backbone is built as before. keras.models.clone_model then rebuilds its graph,
reusing every original layer (and so every pretrained weight) except the "_identity" layers. These
are replaced by a DropPath layer. In training, DropPath zeroes the whole residual branch of a
sample with probability p and scales the kept branches by 1/(1-p). At prediction time it is the
identity. It has no weights, and its random state lives in a Keras SeedGenerator. The EMA averages
only trainable weights, so it is unaffected. The file stops if no identity layers are found, so
the tag cannot be silently false.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop path rising linearly to 0.1 over the 18 blocks, as in the ConvNeXt-T recipe) on ConvNeXtTiny in the best EMA 160 px tight-crop rung"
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
DROP_PATH = 0.1         # drop probability of the last block; linear from 0 at the first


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

    class DropPath(keras.layers.Layer):
        """Stochastic depth: drop the whole residual branch of a sample with probability rate."""

        def __init__(self, rate, seed=0, **kwargs):
            super().__init__(**kwargs)
            self.rate = float(rate)
            self.seed_generator = keras.random.SeedGenerator(int(seed))

        def call(self, x, training=None):
            if not training or self.rate <= 0.0:
                return x
            keep = 1.0 - self.rate
            shape = (ops.shape(x)[0],) + (1,) * (len(x.shape) - 1)
            u = keras.random.uniform(shape, seed=self.seed_generator, dtype="float32")
            mask = ops.floor(u + keep) / keep
            return x * ops.cast(mask, x.dtype)

        def compute_output_shape(self, input_shape):
            return input_shape

        def get_config(self):
            cfg = super().get_config()
            cfg.update({"rate": self.rate})
            return cfg

    return DropPath


def add_stochastic_depth(backbone):
    """Rebuild the ConvNeXt graph with DropPath in place of the no-op '_identity' branch layers."""
    import keras

    DropPath = _make_drop_path_class()
    names = [l.name for l in backbone.layers
             if l.name.endswith("_identity") or l.name.endswith("_stochastic_depth")]
    if not names:
        raise RuntimeError("no residual-branch identity layers found in the ConvNeXt backbone")
    n = len(names)
    rates = {nm: (DROP_PATH * i / max(n - 1, 1)) for i, nm in enumerate(names)}
    seeds = {nm: 1000 + i for i, nm in enumerate(names)}

    def clone_fn(layer):
        name = getattr(layer, "name", None)
        if name in rates:
            return DropPath(rates[name], seed=seeds[name], name=name)
        return layer  # reuse the pretrained layer and its weights

    new = keras.models.clone_model(backbone, clone_function=clone_fn)
    n_dp = sum(isinstance(l, DropPath) for l in new.layers)
    if n_dp != n:
        raise RuntimeError(f"stochastic depth inserted in {n_dp} of {n} blocks")
    return new


def build_model(answer_means):
    import keras

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    backbone = add_stochastic_depth(backbone)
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
