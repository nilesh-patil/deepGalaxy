"""Rung: the EMA ConvNeXtTiny rung (757b135acb2a, 0.1749) with stochastic depth switched on.

One named step: everything else is unchanged. That covers ConvNeXtTiny (ImageNet), the tight 50 %
crop at 160 px, masked MSE, AdamW with the wall-clock cosine schedule, the EMA of the weights for
prediction and the 8-view dihedral TTA. The step is stochastic depth (drop path) in the
residual branches of the backbone.

Why: the 2025 baselines of this data collection were trained with stochastic depth at the
values of the original papers. ConvNeXt-T fine-tuning on ImageNet-1k uses a rate of 0.1,
rising linearly from 0 in the first block to 0.1 in the last. Without it, the residual
branches can co-adapt, so the model overfits as epochs add up. The 7200 s final run sees about
six times as many epochs as a rung, so this matters there even more. At prediction time drop
path is the identity, so prediction costs nothing more.

How: keras.applications.ConvNeXtTiny builds every block with an identity layer
(an Activation named '..._identity') where drop path would go when its rate is zero.
keras.models.clone_model is called with a clone function that returns the same, already
loaded, layer objects. Only the 18 identity layers are swapped for a DropPath layer with its
own SeedGenerator, as JAX tracing requires. The ImageNet weights are therefore kept exactly,
and no internal Keras module is touched. A DropPath layer drops a whole sample's residual
branch with probability rate and scales the kept ones by 1 / (1 - rate). The file stops if it
does not find exactly 18 identity layers, so the tags never claim a step that did not happen.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop path rising linearly from 0 to 0.1 over the 18 ConvNeXt blocks) on the best EMA ConvNeXtTiny 160 px tight-crop rung"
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
DROP_PATH = 0.1         # rate in the last block; linear from 0 in the first
N_BLOCKS = 18           # ConvNeXt-T: 3 + 3 + 9 + 3 blocks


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


def _with_drop_path(backbone):
    """Clone the backbone graph, reusing its loaded layers, with DropPath in place of the block identities."""
    import keras
    from keras import ops

    class DropPath(keras.layers.Layer):
        def __init__(self, rate, seed=0, **kwargs):
            super().__init__(**kwargs)
            self.rate = float(rate)
            self.seed_gen = keras.random.SeedGenerator(seed)

        def call(self, x, training=None):
            if not training or self.rate <= 0.0:
                return x
            keep = 1.0 - self.rate
            shape = (ops.shape(x)[0],) + (1,) * (len(x.shape) - 1)
            u = keras.random.uniform(shape, seed=self.seed_gen)
            mask = ops.cast(u < keep, x.dtype)
            return x * mask / ops.cast(keep, x.dtype)

        def compute_output_shape(self, input_shape):
            return input_shape

    ids = [l for l in backbone.layers
           if isinstance(l, keras.layers.Activation) and l.name.endswith("_identity")]
    if len(ids) != N_BLOCKS:
        raise RuntimeError(f"expected {N_BLOCKS} block identity layers, found {len(ids)}")
    swap = {}
    for i, l in enumerate(ids):
        rate = DROP_PATH * i / (N_BLOCKS - 1)
        swap[id(l)] = DropPath(rate, seed=1000 + i, name=l.name.replace("_identity", "_drop_path"))

    def clone_fn(layer):
        return swap.get(id(layer), layer)

    new = keras.models.clone_model(backbone, clone_function=clone_fn)
    n_dp = sum(isinstance(l, DropPath) for l in new.layers)
    if n_dp != N_BLOCKS:
        raise RuntimeError(f"drop path inserted in {n_dp} blocks instead of {N_BLOCKS}")
    return new


def build_model(answer_means):
    import keras

    base = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    backbone = _with_drop_path(base)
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
