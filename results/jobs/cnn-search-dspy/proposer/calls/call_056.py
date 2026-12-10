"""Best recipe (a5a1072f4ece, rebuilt from its description) with ONE step: denser rotation TTA.

Base, rebuilt from its description:
* keras.applications ConvNeXtTiny, ImageNet weights, 160 px input, include_preprocessing=True
  (it takes 0..255 floats), average pooling. Head: LayerNormalization(eps 1e-6, float32) ->
  Dropout(0.2) -> Dense(30, sigmoid, float32) whose bias starts at logit(answer means).
  mixed_float16.
* Loss: masked mean squared error on the vote fractions of the asked questions.
* Loader: 7 spawn workers. Each image is decoded at FULL resolution (no draft mode); the crop
  side is 50% of the frame with +-6% scale jitter and a +-2.5% centre shift. A sub-square just
  large enough for any rotation is cut around the centre, rotated by a uniform 0-360 degree angle
  (bilinear), then the crop box is resized to 160 px (bilinear); random h/v flips; uint8 out.
* AdamW, weight decay 0.05 (not on 1-D weights: biases, norm scales/offsets, layer scales).
  Layer-wise LR decay: head x1, stage s x0.75^(4-s), the downsampling block in front of stage
  d+1 x0.75^(4-(d+1)), stem x0.75^5. Peak LR 4e-4, linear warm-up over the first 3% of the
  time, cosine to zero; the schedule runs on ctx.time_left(), so it works for 240 s, 1200 s
  and 7200 s budgets.
* EMA of the trainable weights only (never batch statistics), started at half of the run, with
  a window of 10% of the estimated total steps (from the measured step rate); the EMA weights
  are used for prediction.

The one change: test-time augmentation over 8 base rotation angles (0, 11.25, ..., 78.75
degrees) instead of 4 (0, 22.5, 45, 67.5), each with the 8 dihedral views (rot90 x flip) and
the 3 crop scales 0.95/1.0/1.05: 192 views per galaxy instead of 96. Together with the dihedral
group this samples the rotation circle every 11.25 degrees instead of every 22.5. Dense
in-distribution TTA was the most reliable lever so far; this tests whether it is saturated at
96 views. Training is untouched. Cost estimate: 24 batches of 512 views per 64 galaxies, about
10-15 s per 100 galaxies on the L4, well under the 60 s limit; the prediction shape stays
(512, 160, 160, 3), compiled once and warmed up before returning.
"""

import math
import multiprocessing
import os
import re
import time
from collections import deque

import numpy as np
from PIL import Image

IDEA = "best ConvNeXtTiny recipe (50% full-res crop, layer-wise LR decay, EMA) with 192-view TTA: 8 base angles every 11.25 deg instead of 4"
CATEGORY = "data"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny imagenet weights"
INPUT_PX = 160
LOSS = "masked mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
WORKERS = 7
AHEAD = 32
CROP_FRAC = 0.50
SCALE_JITTER = 0.06
SHIFT = 0.025
PEAK_LR = 4e-4
WARMUP = 0.03
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
EMA_START = 0.5
EMA_WINDOW = 0.10
STOP_MARGIN = 80.0
TTA_ANGLES = tuple(11.25 * k for k in range(8))
TTA_SCALES = (0.95, 1.0, 1.05)
BILINEAR = Image.Resampling.BILINEAR


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """Full-res tight crop, rotated about the centre, resized to INPUT_PX; uint8 (H, W, 3)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    frame = min(w, h)
    side = CROP_FRAC * frame
    if train:
        side *= rng.uniform(1 - SCALE_JITTER, 1 + SCALE_JITTER)
        dx, dy = rng.uniform(-SHIFT, SHIFT, 2) * frame
        angle = float(rng.uniform(0.0, 360.0))
    else:
        side *= scale
        dx = dy = 0.0
    cx, cy = w / 2.0 + dx, h / 2.0 + dy
    icx, icy = int(round(cx)), int(round(cy))
    half = int(math.ceil(side / 2.0 * 1.4143)) + 2
    sub = img.crop((icx - half, icy - half, icx + half, icy + half))
    if angle:
        sub = sub.rotate(angle, resample=BILINEAR)
    ox, oy = half + (cx - icx), half + (cy - icy)
    box = (ox - side / 2.0, oy - side / 2.0, ox + side / 2.0, oy + side / 2.0)
    out = np.asarray(sub.resize((INPUT_PX, INPUT_PX), BILINEAR, box=box), dtype=np.uint8)
    if train:
        if rng.random() < 0.5:
            out = out[:, ::-1]
        if rng.random() < 0.5:
            out = out[::-1]
    return np.ascontiguousarray(out)


# --- loader processes ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows):
    rng = np.random.default_rng(0)
    pending = deque()

    def rows():
        while True:
            order = rng.permutation(n_rows)
            for lo in range(0, n_rows - BATCH + 1, BATCH):
                yield order[lo:lo + BATCH]

    source = rows()
    while True:
        while len(pending) < AHEAD:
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
    m = re.search(r"downsampling_(?:block|layernorm|conv)_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - (int(m.group(1)) + 1))
    m = re.search(r"stage_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - int(m.group(1)))
    if "stem" in path:
        return LAYER_DECAY ** 5
    return 1.0


def dihedral(x):
    """(n, H, W, C) -> (8n, H, W, C): the 4 quarter turns, each with and without a mirror."""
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
    base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet",
                                           input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg",
                                           include_preprocessing=True)
    inp = keras.Input((INPUT_PX, INPUT_PX, 3))
    x = base(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32")(x)
    x = keras.layers.Dropout(0.2)(x)
    means = np.clip(np.asarray(ctx.answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(means / (1 - means)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias))(x)
    model = keras.Model(inp, out)

    tvars = model.trainable_variables
    factors = {v.path: lr_factor(v.path) for v in tvars}
    counts = {}
    for f in factors.values():
        counts[round(f, 4)] = counts.get(round(f, 4), 0) + 1
    print("layer-wise LR factors (factor: n variables):", sorted(counts.items()))

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = factors.get(variable.path, 1.0)
            return super().update_step(gradient, variable, learning_rate * f)

    opt = LayerwiseAdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_list=[v for v in tvars if len(v.shape) <= 1])
    except Exception as e:  # keep training even if the exclusion API differs
        print("weight-decay exclusion not applied:", e)
    model.compile(optimizer=opt, loss=masked_mse)

    def _ema_update(e, w, d):
        return [ei * d + wi.astype(ei.dtype) * (1.0 - d) for ei, wi in zip(e, w)]

    ema_update = jax.jit(_ema_update, donate_argnums=(0,))

    t_avail = None
    steps = 0
    t1 = None
    s1 = 0
    ema = None
    decay = None
    while True:
        tl = ctx.time_left()
        if tl <= STOP_MARGIN:
            break
        if t_avail is None:
            t_avail = max(tl - STOP_MARGIN, 1.0)
        frac = min(max(1.0 - (tl - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP) * 0.5 * (1.0 + math.cos(math.pi * frac))
        xb, yb = next(feed)
        opt.learning_rate = lr
        model.reset_metrics()
        logs = model.train_on_batch(xb.astype(np.float32), yb, return_dict=True)
        ctx.step(len(xb), float(logs["loss"]))
        steps += 1
        if steps == 1:
            t1, s1 = time.time(), steps

        if ema is None and frac >= EMA_START and steps >= 2:
            elapsed = max(time.time() - t1, 1e-3)
            rate = max(steps - s1, 1) / elapsed
            est_total = steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
            window = max(20.0, EMA_WINDOW * est_total)
            decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
            ema = [jnp.array(v.value, dtype=jnp.float32) for v in tvars]
            print(f"EMA start at step {steps}, est. total {est_total:.0f}, window {window:.0f}")
        elif ema is not None:
            ema = ema_update(ema, [v.value for v in tvars], decay)

    pool.terminate()
    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    n_views = 8 * BATCH
    model.predict_on_batch(np.zeros((n_views, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        imgs = [im if im.mode == "RGB" else im.convert("RGB") for im in images]
        n = len(imgs)
        total = np.zeros((n, 30), np.float64)
        count = 0
        for ang in TTA_ANGLES:
            for sc in TTA_SCALES:
                xb = np.stack([preprocess(im, False, angle=ang, scale=sc) for im in imgs])
                if n < BATCH:
                    xb = np.concatenate([xb, np.zeros((BATCH - n,) + xb.shape[1:], np.uint8)])
                views = dihedral(xb).astype(np.float32)
                p = np.asarray(model.predict_on_batch(views), np.float64).reshape(8, BATCH, 30)
                total += p.sum(0)[:n]
                count += 8
        return np.clip(total / count, 0.0, 1.0).astype(np.float32)

    return {"predict": predict, "model": model}
