"""Rung: denser in-distribution test-time augmentation on the best recipe (8 base angles, 192 views).

Base: candidate a5a1072f4ece, rebuilt from its description (its file is not shown), together with
the 96-view dense TTA that a later rung added on top of it. Everything from that recipe is kept:
  * keras.applications ConvNeXtTiny, ImageNet weights, 160 px input, include_preprocessing=True,
    mixed_float16; head = global average pool -> LayerNorm (float32) -> Dropout 0.2 -> 30 sigmoid
    outputs whose bias starts at the logit of the mean training vote fraction.
  * masked MSE on the vote fractions of asked questions.
  * loader: 7 spawn workers, full-resolution decode (no draft), tight central crop of 50% of the
    frame with +-6% scale jitter and +-3% centre shift; a sub-square just large enough is cut,
    rotated by a uniform 0-360 degree angle (bilinear), resized to 160 px, random h/v flips.
  * AdamW (weight decay 0.05, none on biases / norms / layer scales) with layer-wise LR decay:
    head 4e-4, x0.75 per ConvNeXt stage going down, stem 0.75^5; wall-clock warm-up and cosine.
  * EMA of the trainable weights (never of normalisation statistics) on the GPU from half the
    run, window 10% of the estimated total steps, used for prediction.

The ONE step: the test-time average uses 8 PIL rotation angles (every 11.25 degrees from 0 to
78.75) instead of 4 (every 22.5 degrees), still crossed with the 8 dihedral views and the crop
scales 0.95 / 1.0 / 1.05, so 192 views instead of 96. With the quarter turns this samples the
full circle every 11.25 degrees, exactly the distribution the network was trained on (uniform
rotations). Dense in-distribution TTA has been the most reliable lever so far and costs no
training time. Prediction cost: 24 forward passes of 512 images per call of up to 64 galaxies,
about 10-15 s per 100 images, well under the 60 s limit; the crops are prepared once per image
decode in a small thread pool.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "best recipe (ConvNeXtTiny 160 px, 50% full-res crop, layer decay, EMA) with test-time averaging over 8 rotation angles x 8 dihedral x 3 scales = 192 views instead of 96"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.50        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.03       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
WORKERS = 7
STOP_MARGIN = 85        # seconds kept for EMA swap, compiling the prediction step and returning
EMA_START = 0.5
EMA_WINDOW_FRAC = 0.10
TTA_ANGLES = tuple(11.25 * k for k in range(8))
TTA_SCALES = (0.95, 1.0, 1.05)


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """PIL image (full resolution) -> (INPUT_PX, INPUT_PX, 3) uint8."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s * scale
    cx = cy = s / 2.0
    if train:
        angle = float(rng.uniform(0.0, 360.0))
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    half = side / 2.0
    ix, iy = int(round(cx)), int(round(cy))
    r = int(math.ceil(half * 1.4143)) + 2
    sub = img.crop((ix - r, iy - r, ix + r, iy + r))
    if angle:
        sub = sub.rotate(float(angle), resample=Image.BILINEAR)
    dx, dy = cx - ix, cy - iy
    box = (r + dx - half, r + dy - half, r + dx + half, r + dy + half)
    out = sub.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=box)
    x = np.asarray(out, dtype=np.uint8)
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


def lr_factor(path):
    """Layer-wise LR factor from a variable path: head 1, stage s 0.75^(4-s), stem 0.75^5."""
    m = re.search(r"downsampling_block_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - (int(m.group(1)) + 1))
    m = re.search(r"stage_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - int(m.group(1)))
    if "stem" in path:
        return LAYER_DECAY ** 5
    return 1.0


def make_optimizer():
    import keras

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            path = getattr(variable, "path", None) or variable.name
            f = lr_factor(path)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    return opt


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
    return keras.Model(inp, out, name="convnext_tiny_votes")


def _dihedral(x):
    """(n, h, w, c) -> (8n, h, w, c): the 8 flips / quarter turns of a square image."""
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        views.append(r)
        views.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(views, axis=0))


def train(ctx):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial

    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)
    opt = make_optimizer()
    model.compile(optimizer=opt, loss=masked_mse)

    train_vars = list(model.trainable_variables)
    counts = {}
    for v in train_vars:
        f = round(lr_factor(getattr(v, "path", None) or v.name), 4)
        counts[f] = counts.get(f, 0) + 1
    print("layer-wise LR factors (factor: n variables):", dict(sorted(counts.items())), flush=True)

    @partial(jax.jit, donate_argnums=(0,))
    def ema_update(ema, ws, d):
        return [e * d + w.astype(e.dtype) * (1.0 - d) for e, w in zip(ema, ws)]

    ema = None
    ema_decay = None
    steps = 0
    t_rate0 = None
    n_rate0 = 0

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        steps += 1
        ctx.step(len(x), float(logs["loss"]))

        if steps == 5:
            t_rate0, n_rate0 = time.time(), steps
        if frac >= EMA_START:
            ws = [v.value for v in train_vars]
            if ema is None:
                if t_rate0 is not None and steps > n_rate0:
                    rate = (steps - n_rate0) / max(time.time() - t_rate0, 1e-3)
                else:
                    rate = steps / max(frac * t_avail, 1e-3)
                est_total = steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
                window = max(20.0, EMA_WINDOW_FRAC * est_total)
                ema_decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
                ema = [jnp.array(w, dtype=jnp.float32, copy=True) for w in ws]
                print(f"EMA from step {steps}, estimated total {est_total:.0f}, window {window:.0f}", flush=True)
            else:
                ema = ema_update(ema, ws, ema_decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(train_vars, ema):
            v.assign(e)

    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    threads = ThreadPoolExecutor(8)
    views = [(a, s) for a in TTA_ANGLES for s in TTA_SCALES]

    def predict(images):
        imgs = [im.convert("RGB") for im in images]
        for im in imgs:
            im.load()
        n = len(imgs)
        total = np.zeros((BATCH, 30), np.float64)
        for angle, scale in views:
            crops = list(threads.map(lambda im: preprocess(im, False, None, angle, scale), imgs))
            x = np.stack(crops).astype(np.float32)
            if n < BATCH:  # one fixed shape, so the prediction step is compiled once
                x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
            p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30)
            total += p.sum(0)
        p = total / (8 * len(views))
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
