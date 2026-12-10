"""Rung: the best recipe with denser in-distribution test-time augmentation (192 views instead of 96).

Base: a5a1072f4ece (ImageNet ConvNeXtTiny at 160 px, tight 50% crop at full-resolution decode,
EMA of the weights, layer-wise LR decay), rebuilt from its description, together with the 96-view
dense TTA that was measured on it (4 rotation angles x 3 crop scales x 8 dihedral views, held-out
0.1784). All training parts are kept as described:
  * keras.applications ConvNeXtTiny, imagenet weights, include_preprocessing=True, 0..255 input;
    head LayerNorm (float32) -> Dropout 0.2 -> Dense(30, sigmoid, float32), bias = logit(answer means)
  * mixed_float16, masked MSE on the vote fractions of asked questions
  * spawn loader with 7 workers, full-resolution decode, 50% crop with +-6% scale jitter and +-2.5%
    centre shift, sub-square cut before a uniform 0-360 degree rotation, resize to 160, h/v flips
  * AdamW (wd 0.05, no decay on bias/gamma/beta/layer_scale), layer-wise LR decay 0.75 per stage
    (stem 0.75^5), head peak 4e-4, wall-clock warm-up + cosine
  * EMA of the trainable weights from half of the run, window 10% of the estimated total steps,
    never touching any normalisation statistics (ConvNeXt has none)

The ONE step: test-time augmentation with 8 rotation angles (every 11.25 degrees: 0 .. 78.75)
instead of 4, still x 3 crop scales (0.95/1.0/1.05) x 8 dihedral views = 192 views per galaxy.
Combined with the quarter turns of the dihedral group this samples the rotation circle every
11.25 degrees instead of every 22.5. Dense in-distribution TTA has been the most reliable lever so
far; this tests whether it is saturated at 96 views. Training is unchanged, so any difference in
the score is from the prediction step alone.

Engineering: all crops of a prediction call are packed into chunks of 64 crops (512 dihedral
views), one compiled shape, with no wasted padding for small calls. Crops are cut in a small
thread pool (PIL releases the GIL in rotate/resize). Expected cost: about 10 s per 100 images.
"""

import functools
import math
import multiprocessing
import os
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

IDEA = "best recipe (ConvNeXtTiny 160 px, 50% full-res crop, layer decay, EMA) with 192-view TTA: 8 rotation angles instead of 4, x 3 scales x 8 dihedral"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
CROP_FRAC = 0.50
SHIFT_FRAC = 0.025
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 80
EMA_START = 0.5
EMA_WINDOW_FRAC = 0.10
TTA_ANGLES = tuple(11.25 * k for k in range(8))
TTA_SCALES = (0.95, 1.0, 1.05)


def _crop(img, angle, side, dx, dy):
    """Cut a sub-square around the centre, rotate it, resize the (shifted) box to INPUT_PX."""
    from PIL import Image

    s = min(img.size)
    ci = s // 2
    hw = int(math.ceil((side / 2.0 + max(abs(dx), abs(dy))) * 1.415 + 2))
    hw = min(hw, ci)
    sub = img.crop((ci - hw, ci - hw, ci + hw, ci + hw))
    if angle:
        sub = sub.rotate(float(angle), resample=Image.BILINEAR)
    half = side / 2.0
    box = (hw + dx - half, hw + dy - half, hw + dx + half, hw + dy + half)
    out = sub.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=box)
    return np.asarray(out, dtype=np.uint8)


def _rgb(img):
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.load()
    return img


def preprocess_train(img, rng):
    img = _rgb(img)
    s = min(img.size)
    side = CROP_FRAC * s * (1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER)))
    dx = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    dy = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    x = _crop(img, float(rng.uniform(0.0, 360.0)), side, dx, dy)
    if rng.integers(0, 2):
        x = x[:, ::-1]
    if rng.integers(0, 2):
        x = x[::-1]
    return np.ascontiguousarray(x)


def tta_crops(img):
    """(len(TTA_ANGLES) * len(TTA_SCALES), INPUT_PX, INPUT_PX, 3) uint8 for one image."""
    img = _rgb(img)
    s = min(img.size)
    out = []
    for a in TTA_ANGLES:
        for sc in TTA_SCALES:
            out.append(_crop(img, a, CROP_FRAC * s * sc, 0.0, 0.0))
    return np.stack(out)


# --- loader processes ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess_train(_SPLIT.image(int(i)), rng) for i in rows])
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
    p = path.lower()
    m = re.search(r"stage_(\d)", p)
    if m:
        return LAYER_DECAY ** (4 - int(m.group(1)))
    m = re.search(r"downsampling_(?:block|layernorm|conv)_(\d)", p)
    if m:
        return LAYER_DECAY ** (4 - (int(m.group(1)) + 1))
    if "stem" in p:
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
    x = keras.layers.Dropout(0.2, name="head_dropout")(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_votes")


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
    from keras import ops

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))
    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = lr_factor(variable.path)
            if f != 1.0:
                learning_rate = ops.multiply(learning_rate, f)
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    counts = {}
    for v in model.trainable_variables:
        f = round(lr_factor(v.path), 4)
        counts[f] = counts.get(f, 0) + 1
    print("layer-decay factors (factor: n variables):", dict(sorted(counts.items())), flush=True)
    model.compile(optimizer=opt, loss=masked_mse)

    tv = model.trainable_variables

    @functools.partial(jax.jit, donate_argnums=(0,))
    def ema_update(ema, w, d):
        return [e * d + x * (1.0 - d) for e, x in zip(ema, w)]

    ema = None
    decay = None
    steps = 0
    t_ref = s_ref = None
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
            t_ref, s_ref = ctx.time_left(), steps
        if ema is None and frac >= EMA_START:
            if t_ref is not None and t_ref > ctx.time_left():
                rate = (steps - s_ref) / (t_ref - ctx.time_left())
            else:
                rate = steps / max(frac * t_avail, 1.0)
            total = steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
            window = max(20.0, EMA_WINDOW_FRAC * total)
            decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
            ema = [jnp.array(v.value, copy=True) for v in tv]
            print(f"EMA from step {steps}, est. total {total:.0f}, window {window:.0f}", flush=True)
        elif ema is not None:
            ema = ema_update(ema, [v.value for v in tv], decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    chunk = 8 * BATCH
    model.predict_on_batch(np.zeros((chunk, INPUT_PX, INPUT_PX, 3), np.float32))
    n_views = len(TTA_ANGLES) * len(TTA_SCALES)
    threads = ThreadPoolExecutor(8)

    def predict(images):
        n = len(images)
        crops = np.concatenate(list(threads.map(tta_crops, images)), axis=0)  # (n * n_views, ...)
        m = len(crops)
        pad = (-m) % BATCH
        if pad:
            crops = np.concatenate([crops, np.zeros((pad,) + crops.shape[1:], np.uint8)])
        outs = []
        for lo in range(0, len(crops), BATCH):
            v = _dihedral(crops[lo:lo + BATCH]).astype(np.float32)
            p = np.asarray(model.predict_on_batch(v), np.float64).reshape(8, BATCH, 30).mean(0)
            outs.append(p)
        p = np.concatenate(outs, axis=0)[:m].reshape(n, n_views, 30).mean(1)
        return np.clip(p, 0.0, 1.0)

    return {"predict": predict, "model": model}
