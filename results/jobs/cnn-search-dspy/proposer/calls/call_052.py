"""Best recipe rebuilt from its description (a5a1072f4ece plus the 96-view dense TTA rung), ONE step:
the test-time augmentation samples 8 PIL base angles (every 11.25 degrees) instead of 4.

Base, rebuilt from its description (a5a1072f4ece, the best rung on the table, together with the
dense-TTA rung measured on top of it):
* keras.applications.ConvNeXtTiny, ImageNet weights, 160 px input, include_preprocessing=True
  (takes 0..255 floats), global average pooling. Head: LayerNormalization (float32) -> Dropout 0.2
  -> Dense(30, sigmoid, float32) with the bias at logit(answer means). mixed_float16.
* Loss: masked MSE over the cells that have a target.
* Loader: 7 spawn workers, full-resolution decode (no draft), tight 50% central crop with +-6%
  scale jitter and +-2.5% centre shift, a sub-square just large enough is cut first and rotated by a
  uniform 0-360 degree angle (bilinear), then resized to 160 px; random h/v flips; uint8.
* AdamW (weight decay 0.05, not on bias/gamma/beta/layer_scale), peak LR 4e-4 with warm-up over 3%
  and cosine decay on the wall clock; layer-wise LR decay 0.75 per ConvNeXt stage (stage s gets
  0.75^(4-s), downsampling block d gets the factor of stage d+1, the stem 0.75^5, head 1).
* EMA of the trainable weights (never batch-norm style statistics; there are none here) from half
  of the run, window 10% of the estimated number of steps; EMA weights are used for prediction.

The one change: TTA. The base averages 4 PIL angles (0, 22.5, 45, 67.5) x 3 crop scales
(0.95, 1.0, 1.05) x 8 dihedral views = 96 views. Here the PIL angles are 0, 11.25, ..., 78.75
(8 angles), so together with the 4 right-angle rotations the test rotations cover the circle every
11.25 degrees: 8 x 3 x 8 = 192 views, all in the training distribution (training rotates uniformly
over 0-360). Dense in-distribution TTA was the most reliable lever so far; this tests whether it
is saturated at 96 views.

Engineering for the prediction budget: every view of every image goes into one stream of
fixed-size batches of 512 (one compiled shape, the last batch padded), so the cost is
proportional to the number of real images (16 trial images cost a quarter of a batch of 64).
Estimated cost: about 20-30 s per 100 images, below the 60 s limit.
"""

import math
import multiprocessing
import os
import re
import time
from collections import deque

import numpy as np
from PIL import Image

IDEA = "best recipe (ConvNeXtTiny imagenet 160 px, tight full-res crop, LLRD, EMA, head LayerNorm) with 192-view TTA: 8 PIL base angles instead of 4"
CATEGORY = "data"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny imagenet weights"
INPUT_PX = 160
LOSS = "masked mean squared error on the vote fractions of asked questions (sigmoid outputs)"

PX = 160
BATCH = 64
WORKERS = 7
AHEAD = 32
CROP_FRAC = 0.50
SCALE_JITTER = 0.06
SHIFT = 0.025
PEAK_LR = 4e-4
WARMUP = 0.03
WEIGHT_DECAY = 0.05
LAYER_DECAY = 0.75
EMA_START = 0.5
EMA_WINDOW_FRAC = 0.10
STOP_MARGIN = 80.0
TTA_ANGLES = tuple(11.25 * i for i in range(8))
TTA_SCALES = (0.95, 1.0, 1.05)
PRED_BATCH = 512


def _view(rgb, s, cx, cy, angle):
    """Square of side s centred on (cx, cy), rotated by angle degrees, resized to PX; uint8."""
    icx, icy = int(round(cx)), int(round(cy))
    h = int(math.ceil(s * 0.5 * 1.4143)) + 2
    sub = rgb.crop((icx - h, icy - h, icx + h, icy + h))
    if angle:
        sub = sub.rotate(angle, resample=Image.BILINEAR)
    ox, oy = h + (cx - icx), h + (cy - icy)
    box = (ox - s / 2, oy - s / 2, ox + s / 2, oy + s / 2)
    return np.asarray(sub.resize((PX, PX), Image.BILINEAR, box=box), dtype=np.uint8)


def _rgb(img):
    return img if img.mode == "RGB" else img.convert("RGB")


def preprocess_train(img, rng):
    rgb = _rgb(img)
    w, hh = rgb.size
    s = CROP_FRAC * w * rng.uniform(1 - SCALE_JITTER, 1 + SCALE_JITTER)
    dx, dy = rng.uniform(-SHIFT, SHIFT, 2) * w
    x = _view(rgb, s, w / 2 + dx, hh / 2 + dy, float(rng.uniform(0, 360)))
    if rng.random() < 0.5:
        x = x[:, ::-1]
    if rng.random() < 0.5:
        x = x[::-1]
    return np.ascontiguousarray(x)


def preprocess_test(rgb, angle, scale):
    w, hh = rgb.size
    return _view(rgb, CROP_FRAC * w * scale, w / 2, hh / 2, angle)


# --- loader processes ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess_train(_SPLIT.image(int(i)), rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=AHEAD):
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
    y_true = ops.cast(y_true, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def lr_factor(path):
    m = re.search(r"stage_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - int(m.group(1)))
    m = re.search(r"downsampling_(?:block|conv|layernorm)_(\d+)", path)
    if m:
        return LAYER_DECAY ** (3 - int(m.group(1)))
    if "stem" in path:
        return LAYER_DECAY ** 5
    return 1.0


def _dihedral(c):
    out = []
    for k in range(4):
        r = np.rot90(c, k, axes=(1, 2))
        out.append(r)
        out.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(out, axis=0))


def train(ctx):
    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet", input_shape=(PX, PX, 3),
                                           pooling="avg", include_preprocessing=True)
    means = np.clip(np.asarray(ctx.answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias0 = np.log(means / (1 - means)).astype(np.float32)
    inp = keras.Input((PX, PX, 3), dtype="float32")
    x = base(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_ln")(x)
    x = keras.layers.Dropout(0.2, name="head_dropout")(x)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32", name="head_dense",
                             bias_initializer=keras.initializers.Constant(bias0))(x)
    model = keras.Model(inp, out)

    factors = {v.path: lr_factor(v.path) for v in model.trainable_variables}
    groups = {}
    for f in factors.values():
        groups[round(f, 4)] = groups.get(round(f, 4), 0) + 1
    print("layer-wise LR factor groups (factor: n variables):", groups, flush=True)

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = factors.get(variable.path, 1.0)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerwiseAdamW(learning_rate=PEAK_LR * 0.002 / WARMUP, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception as e:  # keep training even if the exclusion API differs
        print("weight-decay exclusion failed:", e, flush=True)
    model.compile(optimizer=opt, loss=masked_mse)

    def ema_update_fn(e, w, d):
        return jax.tree_util.tree_map(lambda a, b: a * d + b.astype(a.dtype) * (1.0 - d), e, w)

    ema_update = jax.jit(ema_update_fn, donate_argnums=(0,))

    t_start = ctx.time_left()
    t_avail = max(t_start - STOP_MARGIN, 1.0)
    steps = 0
    ema = None
    decay = None
    tvars = model.trainable_variables
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = lr
        xb, yb = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(xb.astype(np.float32), yb, return_dict=True)
        steps += 1
        ctx.step(len(xb), float(logs["loss"]))
        if frac >= EMA_START:
            if ema is None:
                est_total = steps / max(frac, 1e-3)
                window = max(20.0, EMA_WINDOW_FRAC * est_total)
                decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
                ema = [jnp.array(v.value, copy=True) for v in tvars]
                print(f"EMA start at step {steps}, window {window:.0f}", flush=True)
            else:
                ema = ema_update(ema, [v.value for v in tvars], decay)
    pool.terminate()
    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)
    print(f"trained {steps} steps", flush=True)

    def run_batch(xs, idx, total):
        m = len(xs)
        if m < PRED_BATCH:
            xs = np.concatenate([xs, np.zeros((PRED_BATCH - m,) + xs.shape[1:], xs.dtype)])
        p = np.asarray(model.predict_on_batch(xs.astype(np.float32)), np.float64)[:m]
        np.add.at(total, idx, p)

    n_views = len(TTA_ANGLES) * len(TTA_SCALES) * 8

    def predict(images):
        n = len(images)
        total = np.zeros((n, 30), np.float64)
        rgbs = [_rgb(im) for im in images]
        pend_x, pend_i, npend = [], [], 0
        for a in TTA_ANGLES:
            for sc in TTA_SCALES:
                crops = np.stack([preprocess_test(r, a, sc) for r in rgbs])
                pend_x.append(_dihedral(crops))
                pend_i.append(np.tile(np.arange(n), 8))
                npend += 8 * n
                if npend >= PRED_BATCH:
                    X = np.concatenate(pend_x)
                    I = np.concatenate(pend_i)
                    while len(X) >= PRED_BATCH:
                        run_batch(X[:PRED_BATCH], I[:PRED_BATCH], total)
                        X, I = X[PRED_BATCH:], I[PRED_BATCH:]
                    pend_x, pend_i, npend = [X], [I], len(X)
        if npend:
            run_batch(np.concatenate(pend_x), np.concatenate(pend_i), total)
        return np.clip(total / n_views, 0.0, 1.0).astype(np.float32)

    t0 = time.time()
    model.predict_on_batch(np.zeros((PRED_BATCH, PX, PX, 3), np.float32))
    print(f"predict warm-up {time.time() - t0:.1f} s, time left {ctx.time_left():.0f} s", flush=True)
    return {"predict": predict, "model": model}
