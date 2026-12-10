"""Rung: the best ConvNeXtTiny recipe with the central crop tightened from 50% to 40% of the frame.

Starting point. The file of the current best rung (a5a1072f4ece) is not shown, so this file rebuilds
it from f9fb1a8ae2cb plus the measured steps on top of it, as they were described:
  * a tight central crop decoded at FULL resolution (no draft mode) and resized to 160 px
    (0.1768 -> 0.1751),
  * an EMA of the weights used at prediction. It is kept on the GPU, starts at half the run, and its
    window is about 10% of the steps, set from the measured step rate (-> 0.1749),
  * layer-wise learning-rate decay: head 4e-4, x0.75 per ConvNeXt stage going down, stem one step
    lower again. A LayerwiseAdamW subclass scales the learning rate inside update_step (-> 0.1745),
  * the dense test-time average that did best on held-out data (0.1784): 4 PIL-rotated base angles
    (0, 22.5, 45, 67.5 degrees) x 8 dihedral views x crop scales 0.95 / 1.0 / 1.05, so 96 views.

The one named step (CATEGORY "data"). The side of the central crop goes from 0.50 to 0.40 of the
424 px frame. Going from 0.83 to 0.50 was the clearest single gain after the backbone. The images
are scaled per galaxy, so its Petrosian 90% radius is about 50 px and the galaxy is about 100 px
across. A 170 px crop still holds the whole galaxy with room to spare, and at 160 px input it gives
about 25% more pixels to the bulge and the arms. Those are the regions of the four worst questions
(bulge-shape, spiral-winding, bulge-size, arm count). Unlike the 192 px input, which did not help,
this step costs no throughput.

Loader detail. To rotate cheaply at full resolution, each worker first cuts a patch 1.55x the crop
side around the (jittered) centre, rotates only that patch, and resizes the central crop to 160 px.
The black corners of the rotated patch stay outside the crop even at the largest scale jitter.

Everything else is as in f9fb1a8ae2cb: ConvNeXtTiny (ImageNet, keras.applications), head
pool -> LayerNorm -> dropout 0.2 -> 30 sigmoid outputs, masked MSE on the vote fractions of asked
questions, AdamW (weight decay 0.05), batch 64, warm-up then cosine on the wall clock, and
mixed_float16 with a float32 output layer.
"""

import math
import multiprocessing
import os
import re
import time
from collections import deque

import numpy as np

IDEA = "best ConvNeXtTiny recipe (full-res tight crop, EMA, layer-wise LR decay, 96-view TTA) with the central crop tightened from 50% to 40% of the frame"
CATEGORY = "data"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4          # head; each ConvNeXt stage below gets x LAYER_DECAY more
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.40        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.03       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
BIG_FACTOR = 1.55       # patch cut before rotating, relative to the crop side (> sqrt(2) * 1.06)
WORKERS = 7
STOP_MARGIN = 75        # seconds kept for the EMA swap, compiling the prediction step and returning
EMA_START = 0.5         # fraction of the run after which the weight average starts
EMA_WINDOW_FRAC = 0.10  # EMA window as a fraction of the expected total number of steps
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)


def _decode(img):
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _crop_view(img, cx, cy, side, angle, scale=1.0):
    """Rotate a patch around (cx, cy) by angle, resize its central side*scale square to INPUT_PX."""
    from PIL import Image

    big = int(math.ceil(side * BIG_FACTOR))
    left = int(round(cx - big / 2.0))
    top = int(round(cy - big / 2.0))
    patch = img.crop((left, top, left + big, top + big))
    if angle:
        patch = patch.rotate(float(angle), resample=Image.BILINEAR)
    c = big / 2.0
    h = side * scale / 2.0
    patch = patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=(c - h, c - h, c + h, c + h))
    return np.asarray(patch, dtype=np.uint8)


def preprocess_train(img, rng):
    """PIL image -> (INPUT_PX, INPUT_PX, 3) uint8 with rotation, crop jitter and flips."""
    img = _decode(img)
    s = img.size[0]
    side = CROP_FRAC * s * (1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER)))
    cx = s / 2.0 + float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    cy = s / 2.0 + float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    x = _crop_view(img, cx, cy, side, float(rng.uniform(0.0, 360.0)))
    if rng.integers(0, 2):
        x = x[:, ::-1]
    if rng.integers(0, 2):
        x = x[::-1]
    return np.ascontiguousarray(x)


def tta_views(img):
    """PIL image -> (len(TTA_ANGLES) * len(TTA_SCALES), INPUT_PX, INPUT_PX, 3) uint8."""
    img = _decode(img)
    s = img.size[0]
    side = CROP_FRAC * s
    views = []
    for angle in TTA_ANGLES:
        for scale in TTA_SCALES:
            views.append(_crop_view(img, s / 2.0, s / 2.0, side, angle, scale))
    return np.stack(views)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess_train(_SPLIT.image(int(i)), rng) for i in rows])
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
    return keras.Model(inp, out, name="convnext_tiny_votes")


def _var_path(v):
    return str(getattr(v, "path", None) or v.name)


def _depth_of(path):
    """Steps below the head: stage 3 -> 1 ... stage 0 -> 4, stem -> 5; None if not recognised."""
    if "head_norm" in path or "answers" in path:
        return 0
    m = re.search(r"stage_(\d)", path)
    if m:
        return 4 - int(m.group(1))
    m = re.search(r"downsampling_[a-z]+_(\d)", path)
    if m:
        return 3 - int(m.group(1))   # downsampling i sits in front of stage i + 1
    if "stem" in path:
        return 5
    return None


def make_optimizer(keras, model):
    scales = {}
    unknown = 0
    for v in model.trainable_variables:
        d = _depth_of(_var_path(v))
        if d is None:
            unknown += 1
            d = 2
        scales[_var_path(v)] = float(LAYER_DECAY ** d)
    print(f"layer-wise LR: {len(scales)} variables, {unknown} not matched (given depth 2)", flush=True)

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            s = scales.get(_var_path(variable), 1.0)
            return super().update_step(gradient, variable, learning_rate * s)

    opt = LayerwiseAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    return opt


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
    model = build_model(ctx.answer_means)
    opt = make_optimizer(keras, model)
    model.compile(optimizer=opt, loss=masked_mse)

    tv = model.trainable_variables

    def _ema_update(ema, ws, d):
        return [e * d + (1.0 - d) * w.astype(jnp.float32) for e, w in zip(ema, ws)]

    ema_update = jax.jit(_ema_update, donate_argnums=(0,))
    ema = None
    ema_decay = None
    steps = 0
    t_first = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        steps += 1
        if t_first is None:
            t_first = time.time()
        ctx.step(len(x), float(logs["loss"]))

        if frac >= EMA_START:
            if ema is None:
                rate = (steps - 1) / max(time.time() - t_first, 1e-3)
                remaining = rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
                window = max(EMA_WINDOW_FRAC * (steps + remaining), 20.0)
                ema_decay = float(1.0 - 1.0 / window)
                ema = [jnp.array(v.value, dtype=jnp.float32, copy=True) for v in tv]
                print(f"EMA from step {steps}: {rate:.2f} steps/s, window {window:.0f}, decay {ema_decay:.5f}",
                      flush=True)
            else:
                ema = ema_update(ema, [v.value for v in tv], jnp.float32(ema_decay))
    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    pred_shape = (8 * BATCH, INPUT_PX, INPUT_PX, 3)
    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros(pred_shape, np.float32))

    def predict(images):
        n = len(images)
        views = np.stack([tta_views(im) for im in images])  # (n, V, P, P, 3) uint8
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            views = np.concatenate([views, np.zeros((BATCH - n,) + views.shape[1:], np.uint8)])
        n_views = views.shape[1]
        total = np.zeros((BATCH, 30), np.float64)
        for v in range(n_views):
            xb = _dihedral(views[:, v].astype(np.float32))
            p = np.asarray(model.predict_on_batch(xb), np.float64).reshape(8, BATCH, 30).mean(0)
            total += p
        return np.clip(total / n_views, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
