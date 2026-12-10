"""Rung: the best recipe with twice as many in-distribution test-time views (192 instead of 96).

Base: a5a1072f4ece (ConvNeXtTiny with ImageNet weights at 160 px, tight 50% central crop decoded at
full resolution, masked MSE, layer-wise LR decay, EMA of the weights), rebuilt from its description,
together with the 96-view dense test-time augmentation that was measured on top of it (held-out
0.1784). Every training ingredient is kept as described:
  * keras.applications.ConvNeXtTiny(include_top=False, weights='imagenet', 160 px, pooling='avg',
    include_preprocessing=True) on 0..255 float input; head LayerNormalization(1e-6, float32) ->
    Dropout(0.2) -> Dense(30, sigmoid, float32), bias = logit of the training mean of each answer;
    mixed_float16.
  * Loss: mean squared error over the cells that have a target.
  * Loader: 7 spawn workers, batches of 64, about 32 prepared ahead. Full-resolution decode, crop
    side 0.50 x 424 px with +-6% scale jitter and +-3% centre shift; a sub-square just large enough
    for the crop is cut around the centre and rotated by a uniform angle in 0..360 degrees
    (bilinear), then the crop box is resized to 160 px (bilinear), random horizontal / vertical flips.
  * AdamW (weight decay 0.05, no decay on bias / gamma / beta / layer scale), layer-wise LR decay:
    head 1, stage s 0.75^(4-s), downsampling block d 0.75^(3-d), stem 0.75^5. Peak 4e-4, warm-up over
    the first 3% of the time, cosine to zero, all driven by the wall clock.
  * EMA of the trainable weights (on the GPU, jitted, donated buffers) from half the run on, window
    10% of the estimated total number of steps (from the measured step rate); the EMA weights are
    assigned to the model before prediction. No batch-norm statistics exist in ConvNeXt, so nothing
    else is averaged.

The ONE step of this rung: the test-time augmentation. The base averages 4 PIL rotation angles
(0, 22.5, 45, 67.5) x 8 dihedral views x 3 crop scales (0.95, 1.0, 1.05) = 96 views. Here the
rotation angles are every 11.25 degrees (0, 11.25, ..., 78.75), so together with the quarter turns
the predictions cover the circle every 11.25 degrees: 8 x 8 x 3 = 192 views. All views stay inside
the training distribution (training uses arbitrary angles and the same scale range). Cost: about
twice the prediction time of the base, estimated 15-25 s per 100 images, below the 60 s limit.
The stop margin is 90 s so the compile of the 512-image prediction step fits in the budget.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "best recipe (ConvNeXtTiny, tight full-res 50% crop, layer-wise LR decay, EMA) with 192-view TTA: 8 PIL angles every 11.25 deg x 8 dihedral x 3 crop scales, instead of 96 views"
CATEGORY = "data"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
CROP_FRAC = 0.50        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.03       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
WORKERS = 7
STOP_MARGIN = 90        # seconds kept for the EMA copy, compiling the prediction step and returning
EMA_START = 0.5         # fraction of the run after which the EMA starts
EMA_WINDOW_FRAC = 0.10  # EMA window as a fraction of the estimated total number of steps
TTA_ANGLES = tuple(11.25 * k for k in range(8))
TTA_SCALES = (0.95, 1.0, 1.05)


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """PIL image (full resolution) -> (INPUT_PX, INPUT_PX, 3) uint8."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    c = s // 2
    side = CROP_FRAC * s * scale
    dx = dy = 0.0
    if train:
        angle = float(rng.uniform(0.0, 360.0))
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        dx = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        dy = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    # sub-square around the centre, just large enough that the rotated crop never leaves it
    r = int(math.ceil((side * 1.07 / 2.0 + SHIFT_FRAC * s) * 1.415 + 2))
    r = min(r, c)
    sub = img.crop((c - r, c - r, c + r, c + r))
    if angle:
        sub = sub.rotate(float(angle), resample=Image.BILINEAR)
    half = side / 2.0
    px, py = r + dx, r + dy
    box = (px - half, py - half, px + half, py + half)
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
    return keras.Model(inp, out, name="convnext_tiny_gal")


def lr_factor(path):
    """Layer-wise LR factor from a variable path."""
    m = re.search(r"downsampling_block_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - (int(m.group(1)) + 1))
    m = re.search(r"stage_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - int(m.group(1)))
    if "stem" in path:
        return LAYER_DECAY ** 5
    return 1.0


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

    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)

    factors = {v.path: lr_factor(v.path) for v in model.trainable_variables}

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = factors.get(variable.path, 1.0)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=masked_mse)

    tv = model.trainable_variables

    def _ema_update(e, w, d):
        return [ei * d + wi.astype(ei.dtype) * (1.0 - d) for ei, wi in zip(e, w)]

    ema_update = jax.jit(_ema_update, donate_argnums=(0,))
    ema = None
    ema_decay = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    steps = 0
    t_first = None
    steps_at_first = 0
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
        steps += 1
        if t_first is None:
            t_first = time.time()
            steps_at_first = steps

        if frac >= EMA_START:
            if ema is None:
                elapsed = max(time.time() - t_first, 1e-3)
                rate = max(steps - steps_at_first, 1) / elapsed
                remaining = max(ctx.time_left() - STOP_MARGIN, 0.0)
                est_total = steps + rate * remaining
                window = max(20.0, EMA_WINDOW_FRAC * est_total)
                ema_decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
                ema = [jnp.array(v.value, dtype=jnp.float32, copy=True) for v in tv]
            else:
                ema = ema_update(ema, [v.value for v in tv], ema_decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        imgs = [im if im.mode == "RGB" else im.convert("RGB") for im in images]
        n = len(imgs)
        total = np.zeros((BATCH, 30), np.float64)
        views = 0
        for angle in TTA_ANGLES:
            for scale in TTA_SCALES:
                x = np.stack([preprocess(im, False, angle=angle, scale=scale) for im in imgs]).astype(np.float32)
                if n < BATCH:  # one fixed shape, so the prediction step is compiled once
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30)
                total += p.sum(0)
                views += 8
        return np.clip(total / views, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
