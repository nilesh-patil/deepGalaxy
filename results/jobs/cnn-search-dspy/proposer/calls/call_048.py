"""Rung: the best ConvNeXtTiny recipe plus stochastic depth (drop path), the regulariser modern recipes use.

Starting point: candidate a5a1072f4ece (validation RMSE 0.1745). Its file is not in front of me, so
this file rebuilds its recipe from the description of the ladder, starting from the code of
467285e2dfe6:
  * ImageNet-pretrained ConvNeXtTiny (keras.applications, weights='imagenet') at 160 px,
  * tight central crop of 50% of the frame decoded at FULL resolution (no draft mode) and resized to
    160 px, with full random rotations, flips, a small shift and scale jitter,
  * masked mean squared error on the vote fractions of asked questions, sigmoid outputs,
  * AdamW (weight decay 0.05), batch 64, mixed_float16, warm-up then cosine to zero on the wall
    clock,
  * layer-wise learning-rate decay: head 4e-4, x0.75 per ConvNeXt stage (stem and the first
    downsampling go with stage 0), done by an AdamW subclass that scales the rate in update_step,
  * an EMA of the trainable weights (ConvNeXt has no batch norm, so there are no running statistics
    to worry about), started at half of the run with a window of about 10% of the steps, used for
    prediction,
  * prediction: mean over the 8 flips / quarter turns, one compiled batch of 8 x 64 images.

The ONE step: stochastic depth on the residual branches of ConvNeXtTiny, drop_path_rate 0.1 (the
value of the original paper for the Tiny model on ImageNet-1k), rising linearly from 0 at the first
block to 0.1 at the last, as the Keras implementation lays it out. keras.applications.ConvNeXtTiny
does not expose the rate, so the file builds the model through the same function with the rate
replaced (the weight layout is unchanged, drop-path layers hold no weights, so the ImageNet weights
load as usual). The drop-path layer is a small one of this file that draws its random numbers from
a seeded keras.random.SeedGenerator, so it runs inside the compiled JAX training step. At
prediction time it is the identity. The run fails loudly if no drop-path layer ended up in the
model, so the tag cannot be silently false.
Why: the 20 minute rung sees each image only about 5 times, but the 2 h final run sees it ~30
times, where the larger models already overfit; drop path is the standard regulariser of the
modern-convnet recipe (the 2025 baselines of this collection use it) and costs no throughput.
"""

import inspect
import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "ConvNeXtTiny best recipe (tight full-res crop, layer-wise LR decay, EMA) plus stochastic depth, drop_path_rate 0.1 linear over blocks"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4          # head; each ConvNeXt stage below it gets x LAYER_DECAY
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
DROP_PATH = 0.1
CROP_FRAC = 0.50        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.02       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
EMA_START = 0.5         # fraction of the run after which the EMA starts
EMA_WINDOW = 0.10       # EMA window as a fraction of the expected number of steps
WORKERS = 7
STOP_MARGIN = 60        # seconds kept for EMA swap, compiling the prediction step and returning


def preprocess(img, train, rng=None):
    """PIL image (full resolution) -> (INPUT_PX, INPUT_PX, 3) uint8."""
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
        # rotate only a patch large enough to hold the rotated crop (cheaper than the whole frame)
        big = int(math.ceil(side * 1.45)) + 2
        left = int(round(cx - big / 2.0))
        top = int(round(cy - big / 2.0))
        patch = img.crop((left, top, left + big, top + big))
        patch = patch.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
        img = patch
        cx, cy = big / 2.0, big / 2.0
    half = side / 2.0
    box = (cx - half, cy - half, cx + half, cy + half)
    img = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=box)
    x = np.asarray(img, dtype=np.uint8)
    if train:
        if rng.integers(0, 2):
            x = x[:, ::-1]
        if rng.integers(0, 2):
            x = x[::-1]
    return np.ascontiguousarray(x)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=32):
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


def make_drop_path_class():
    import keras
    from keras import ops

    class DropPath(keras.layers.Layer):
        """Stochastic depth on a residual branch: drop the whole branch per sample with prob ``rate``."""

        def __init__(self, drop_path_rate, **kwargs):
            super().__init__(**kwargs)
            self.rate = float(drop_path_rate)
            self.seed_generator = keras.random.SeedGenerator(1337)

        def call(self, x, training=False):
            if not training or self.rate <= 0.0:
                return x
            keep = 1.0 - self.rate
            shape = (ops.shape(x)[0],) + (1,) * (len(x.shape) - 1)
            u = keras.random.uniform(shape, seed=self.seed_generator)
            m = ops.cast(u < keep, x.dtype)
            return x * m / keep

        def compute_output_shape(self, input_shape):
            return input_shape

    return DropPath


def build_backbone():
    """keras.applications ConvNeXtTiny with the drop-path rate replaced (weights load unchanged)."""
    import keras.src.applications.convnext as cv

    DropPath = make_drop_path_class()
    orig_convnext = cv.ConvNeXt
    orig_sd = getattr(cv, "StochasticDepth", None)
    sig = inspect.signature(orig_convnext)

    def patched(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.arguments["drop_path_rate"] = DROP_PATH
        return orig_convnext(*bound.args, **bound.kwargs)

    cv.ConvNeXt = patched
    cv.StochasticDepth = DropPath
    try:
        backbone = cv.ConvNeXtTiny(include_top=False, include_preprocessing=True, weights="imagenet",
                                   input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    finally:
        cv.ConvNeXt = orig_convnext
        if orig_sd is not None:
            cv.StochasticDepth = orig_sd
    n_dp = sum(isinstance(l, DropPath) for l in backbone.layers)
    if n_dp == 0:
        raise RuntimeError("no drop-path layer in the backbone")
    print(f"ConvNeXtTiny with {n_dp} drop-path layers, max rate {DROP_PATH}", flush=True)
    return backbone


def build_model(answer_means):
    import keras

    backbone = build_backbone()
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_droppath"), backbone


def layer_scales(backbone):
    """Variable -> LR multiplier: head 1, stage 3 x0.75, ... stage 0 (with stem) x0.75**4."""
    by_id, by_path = {}, {}
    for layer in backbone.layers:
        name = layer.name
        m = re.search(r"_stage_(\d+)_", name)
        if m:
            stage = int(m.group(1))
        elif "stem" in name:
            stage = 0
        else:
            m = re.search(r"downsampling_block_(\d+)", name)
            stage = int(m.group(1)) + 1 if m else 3
        scale = LAYER_DECAY ** (4 - min(stage, 3))
        for v in layer.trainable_weights:
            by_id[id(v)] = scale
            by_path[v.path] = scale
    return by_id, by_path


def _dihedral(x):
    """(n, h, w, c) -> (8n, h, w, c): the 8 flips / quarter turns of a square image."""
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
    model, backbone = build_model(ctx.answer_means)
    by_id, by_path = layer_scales(backbone)

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            s = by_id.get(id(variable))
            if s is None:
                s = by_path.get(getattr(variable, "path", None), 1.0)
            if s != 1.0:
                learning_rate = learning_rate * s
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerwiseAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    model.compile(optimizer=opt, loss=masked_mse)
    n_scaled = sum(id(v) in by_id for v in model.trainable_variables)
    print(f"{n_scaled} of {len(model.trainable_variables)} variables get a layer-wise LR", flush=True)

    tvars = model.trainable_variables

    @jax.jit
    def ema_update(ema, vals, d):
        return [e * d + v.astype(e.dtype) * (1.0 - d) for e, v in zip(ema, vals)]

    ema = None
    ema_decay = None
    steps = 0
    t_first = None
    steps_at_first = 0
    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        steps += 1
        ctx.step(len(x), float(logs["loss"]))
        if t_first is None:
            t_first = ctx.time_left()
            steps_at_first = steps
        if frac >= EMA_START:
            vals = [v.value for v in tvars]
            if ema is None:
                elapsed = max(t_first - ctx.time_left(), 1e-3)
                rate = max(steps - steps_at_first, 1) / elapsed
                total = steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
                window = max(EMA_WINDOW * total, 10.0)
                ema_decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
                ema = [jnp.array(v, dtype=jnp.float32) for v in vals]
                print(f"EMA from step {steps}, expected {total:.0f} steps, window {window:.0f}", flush=True)
            else:
                ema = ema_update(ema, vals, ema_decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
