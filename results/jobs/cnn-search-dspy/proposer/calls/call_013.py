"""Rung: the best rung (a5a1072f4ece) trained by its own jitted JAX step, dispatched asynchronously.

This rung changes one thing, the training loop. Model, crop, augmentation, loss, layer-wise
learning rates, schedule, EMA and TTA are the same as before.

Why the loop:
  * Every rung so far reached about the same rate, 750-790 images/s, with very different
    networks (ResNet50, ConvNeXtTiny, DenseNet121, and the GPU-augmentation cache run).
  * Going from 160 px to 192 px only lowered the rate by 0.78x, although the pixel count grew
    by 1.44x.
  * Fitting a fixed cost plus a cost per pixel to those two runs gives about 28 ms per step of
    64 images (a third of the step) that does not depend on the network. Most of that is
    train_on_batch itself:
      - it converts the batch on the host,
      - it reads and writes the whole training state,
      - it waits for the loss to come back to numpy before Python can fetch the next batch.
    In that time the GPU has nothing to do.

What the new loop does:
  * keras.Model.stateless_call plus optimizer.stateless_apply inside one jax.jit, with the
    learning rate passed in as an argument.
  * The batch goes to the device as uint8 (4x less to copy) and is cast on the GPU.
  * The loss of step k is read only after step k+1 has been dispatched. While the GPU computes,
    the CPU is already unpickling the next batch.
  * The layer-wise AdamW subclass works unchanged, because Keras' own trainer also uses
    stateless_apply.
  * Precision: bfloat16 instead of float16. With float16 the loss scale would have to be
    handled by hand inside the jitted step. bfloat16 needs no loss scale and runs on the L4's
    tensor cores at the same rate.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "own jitted JAX train step (stateless_call + stateless_apply, async dispatch, uint8 batches, bfloat16 so no loss scaling) instead of Keras train_on_batch, on the best ConvNeXtTiny 160 px layer-decay EMA rung: more images in the same wall clock"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
HEAD_LR = 4e-4
LAYER_DECAY = 0.75
N_STAGES = 4
FALLBACK_MULT = 1.5e-4 / 4e-4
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
    return x, np.ascontiguousarray(_SPLIT.targets[rows], dtype=np.float32)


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
    return keras.Model(inp, out, name="convnext_tiny_votes_jaxloop"), backbone


def stage_depth(name):
    """0 = stem, 1..4 = ConvNeXt stages 0..3 (a downsampling block belongs to the stage after it)."""
    if "stem" in name:
        return 0
    m = re.search(r"downsampling_(?:layernorm|conv|block)_(\d+)", name)
    if m:
        return int(m.group(1)) + 2
    m = re.search(r"_stage_(\d+)_", name)
    if m:
        return int(m.group(1)) + 1
    return None


def layer_multipliers(backbone):
    def leaves(layer):
        subs = getattr(layer, "layers", None)
        if subs:
            for s in subs:
                yield from leaves(s)
        else:
            yield layer

    mult = {}
    matched = 0
    for leaf in leaves(backbone):
        depth = stage_depth(leaf.name)
        if depth is None:
            depth = N_STAGES + 1
        else:
            matched += 1
        for w in leaf.trainable_weights:
            mult[id(w)] = LAYER_DECAY ** (N_STAGES + 1 - depth)
    if matched == 0:
        for k in mult:
            mult[k] = FALLBACK_MULT
    return mult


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

    class LayerwiseAdamW(keras.optimizers.AdamW):
        """AdamW whose learning rate is multiplied per variable (keyed by the variable object)."""

        def __init__(self, lr_mult, **kw):
            super().__init__(**kw)
            self._lr_mult = dict(lr_mult)

        def update_step(self, gradient, variable, learning_rate):
            m = self._lr_mult.get(id(variable), 1.0)
            return super().update_step(gradient, variable, learning_rate * m)

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    model, backbone = build_model(ctx.answer_means)
    mult = layer_multipliers(backbone)
    opt = LayerwiseAdamW(mult, learning_rate=HEAD_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=masked_mse)
    opt.build(model.trainable_variables)

    # the learning-rate variable among the optimizer's variables, set inside the jitted step
    opt_vars = list(opt.variables)
    lr_idx = None
    lr_var = getattr(opt, "_learning_rate", None)
    for i, v in enumerate(opt_vars):
        if v is lr_var:
            lr_idx = i
            break
    if lr_idx is None:
        for i, v in enumerate(opt_vars):
            if "learning_rate" in (getattr(v, "path", "") or v.name):
                lr_idx = i
                break
    if lr_idx is None:
        raise RuntimeError("learning-rate variable of the optimizer not found")

    tvars = model.trainable_variables
    ntvars = model.non_trainable_variables

    def loss_fn(tv, ntv, x, y):
        y_pred, ntv = model.stateless_call(tv, ntv, x, training=True)
        return masked_mse(y, y_pred), ntv

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    @jax.jit
    def train_step(tv, ntv, ov, x, y, lr):
        x = x.astype(jnp.float32)
        ov = list(ov)
        ov[lr_idx] = jnp.asarray(lr, dtype=ov[lr_idx].dtype)
        (loss, ntv), grads = grad_fn(tv, ntv, x, y)
        tv, ov = opt.stateless_apply(ov, grads, tv)
        return tv, ntv, ov, loss

    @jax.jit
    def ema_update(ema, params, decay):
        return [e * decay + (1.0 - decay) * p.astype(jnp.float32) for e, p in zip(ema, params)]

    tv = [v.value for v in tvars]
    ntv = [v.value for v in ntvars]
    ov = [v.value for v in opt_vars]

    ema = None
    decay = 0.99
    step = 0
    rate_mark = None
    pending_loss = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = HEAD_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        x, y = next(feed)
        tv, ntv, ov, loss = train_step(tv, ntv, ov, x, y, np.float32(lr))
        step += 1
        # report the previous step: its loss is ready while this one runs on the GPU
        if pending_loss is not None:
            ctx.step(BATCH, float(pending_loss))
        pending_loss = loss

        if step == 20:
            rate_mark = (ctx.time_left(), step)
        if frac >= EMA_START and step % EMA_EVERY == 0:
            if ema is None:
                total_steps = None
                if rate_mark is not None:
                    dt = rate_mark[0] - ctx.time_left()
                    if dt > 1.0:
                        total_steps = (step - rate_mark[1]) / dt * t_avail
                if total_steps is None:
                    total_steps = 2.0 * step
                decay = 1.0 - EMA_EVERY / max(EMA_WINDOW * total_steps, 10.0 * EMA_EVERY)
                decay = float(min(max(decay, 0.9), 0.9999))
                ema = [jnp.array(p, dtype=jnp.float32) for p in tv]
            else:
                ema = ema_update(ema, tv, jnp.float32(decay))
    if pending_loss is not None:
        ctx.step(BATCH, float(pending_loss))
    pool.terminate()

    for v, val in zip(tvars, tv):
        v.assign(val)
    for v, val in zip(ntvars, ntv):
        v.assign(val)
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
