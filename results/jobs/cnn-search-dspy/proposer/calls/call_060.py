"""Rung: the best ConvNeXtTiny recipe with denser test-time augmentation over rotation angles.

Base: candidate a5a1072f4ece, rebuilt from its description (its file is not shown), together with
the 96-view dense TTA that was measured on it (held-out 0.1784). Everything in that recipe is kept:
  * keras.applications ConvNeXtTiny, ImageNet weights, 160 px input, include_preprocessing (0..255),
    head LayerNorm(1e-6, float32) -> Dropout 0.2 -> Dense(30, sigmoid, float32) with the bias at the
    logit of the training mean of each answer; mixed_float16.
  * masked MSE on the vote fractions of asked questions.
  * loader: 7 spawn workers, full-resolution decode (no draft), tight central crop of 50% of the
    frame with +-6% scale jitter and +-3% centre shift; a sub-square just large enough for the crop
    is cut first, rotated by a uniform 0..360 degree angle (bilinear), then the crop box is resized
    to 160 px (bilinear); random horizontal / vertical flips; uint8 out.
  * AdamW (weight decay 0.05, no decay on bias / gamma / beta / layer scale) with layer-wise LR
    decay: head 1, stage s 0.75^(4-s), downsampling block d like stage d+1, stem 0.75^5.
    Peak 4e-4, 3% warm-up, cosine to zero over the wall clock budget.
  * EMA of the trainable weights (never of any statistics), started at half of the run, window
    10% of the estimated total steps from the measured step rate, used for prediction.

The ONE step: test-time augmentation goes from 4 PIL rotation angles (0, 22.5, 45, 67.5) to 8
(every 11.25 degrees), keeping the 3 crop scales (0.95, 1.0, 1.05) and the 8 dihedral views:
192 views instead of 96. Training is identical, so the difference in RMSE is the effect of the
denser rotation average alone. Every view stays in the training distribution (training uses
arbitrary angles and the same crop scale range). Cost: 24 compiled calls of 512 images per batch of
64 galaxies, about 10-20 s per 100 images, well inside the 60 s limit; each image is converted to
RGB once per call and re-cropped from memory.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "best ConvNeXtTiny recipe (tight full-res crop, layer-wise LR decay, EMA, head LayerNorm) with 192-view TTA: 8 PIL angles every 11.25 deg x 3 crop scales x 8 dihedral views instead of 4 angles (96 views)"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4
WEIGHT_DECAY = 0.05
LAYER_DECAY = 0.75
WARMUP_FRAC = 0.03
CROP_FRAC = 0.50
SHIFT_FRAC = 0.03
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 80
EMA_START = 0.5
EMA_WINDOW_FRAC = 0.10
TTA_ANGLES = tuple(11.25 * k for k in range(8))
TTA_SCALES = (0.95, 1.0, 1.05)


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """PIL image -> (INPUT_PX, INPUT_PX, 3) uint8, full-resolution decode, tight rotated crop."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s * scale
    cx = cy = s / 2.0
    if train:
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        angle = float(rng.uniform(0.0, 360.0))
    ix, iy = int(round(cx)), int(round(cy))
    h = int(math.ceil(side * 0.5 * 1.4143)) + 2
    sub = img.crop((ix - h, iy - h, ix + h, iy + h))
    if angle:
        sub = sub.rotate(float(angle), resample=Image.BILINEAR)
    ox = h + (cx - ix)
    oy = h + (cy - iy)
    half = side / 2.0
    out = sub.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                     box=(ox - half, oy - half, ox + half, oy + half))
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


def make_optimizer():
    import keras

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = lr_factor(variable.path)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    return opt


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
    opt = make_optimizer()
    model.compile(optimizer=opt, loss=masked_mse)

    ema_update = jax.jit(
        lambda e, w, d: [a * d + b.astype(a.dtype) * (1.0 - d) for a, b in zip(e, w)],
        donate_argnums=(0,))

    tvars = model.trainable_variables
    ema = None
    decay = 0.99
    steps = 0
    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    t_first = None
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        steps += 1
        ctx.step(len(x), float(logs["loss"]))
        if t_first is None:
            t_first = ctx.time_left()
            steps_at_first = steps
        if ema is None and frac >= EMA_START:
            elapsed = max(t_first - ctx.time_left(), 1e-3)
            rate = max(steps - steps_at_first, 1) / elapsed
            remaining = max(ctx.time_left() - STOP_MARGIN, 0.0)
            total_est = steps + rate * remaining
            window = max(20.0, EMA_WINDOW_FRAC * total_est)
            decay = 1.0 - 1.0 / window
            ema = [jnp.array(v.value, copy=True) for v in tvars]
        elif ema is not None:
            ema = ema_update(ema, [v.value for v in tvars], decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    n_views = 8 * len(TTA_ANGLES) * len(TTA_SCALES)
    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        rgb = [im if im.mode == "RGB" else im.convert("RGB") for im in images]
        for im in rgb:
            im.load()
        n = len(rgb)
        total = np.zeros((BATCH, 30), np.float64)
        for angle in TTA_ANGLES:
            for scale in TTA_SCALES:
                x = np.stack([preprocess(im, False, angle=angle, scale=scale) for im in rgb]).astype(np.float32)
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
                total += p.reshape(8, BATCH, 30).sum(0)
        return np.clip(total / n_views, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
