"""Rung: layer-wise learning-rate decay 0.85 instead of 0.75 on the best recipe.

Base: a5a1072f4ece, rebuilt from its description (its file is not shown). The rebuild includes
every part of that recipe, plus the 96-view dense test-time average measured on it (held-out
0.1784):
  * keras.applications ConvNeXtTiny, ImageNet weights, 160 px, built-in preprocessing (0..255
    input), mixed_float16.
  * Head: LayerNorm -> Dropout 0.2 -> Dense(30, sigmoid, float32). The bias starts at the logit
    of the mean training vote fraction.
  * Masked MSE on the vote fractions of asked questions.
  * Loader: 7 spawn workers, full-resolution decode, central 50% crop with +-6% scale jitter and
    +-2% centre shift. A sub-square is cut around the crop, rotated by a uniform 0-360 degree
    angle and resized to 160 px. Then random h/v flips.
  * AdamW (weight decay 0.05, none on bias/gamma/beta/layer_scale). The LR is multiplied per
    variable by a layer factor. Peak 4e-4 at the head with a warm-up, then a cosine to zero on
    the wall clock.
  * EMA of the trainable weights (not normalisation statistics) from half the run. The window
    is 10% of the estimated total steps. The EMA weights are used for prediction.
  * TTA: base angles 0/22.5/45/67.5 x crop scales 0.95/1.0/1.05 x 8 dihedral views = 96 views.

The one step is the layer decay: 0.85 per stage instead of 0.75.
  head 1, stage 3 0.85, stage 2 0.72, stage 1 0.61, stage 0 0.52, stem 0.44
  (it was 1, 0.75, 0.56, 0.42, 0.32, 0.24).
The reason: SDSS galaxy images are far from ImageNet photographs. They show smooth light
profiles on dark sky, faint arms and bars, and colour that is physical. The early stages hold
low-level filters (edges, textures, colour contrasts). With 0.75 the stem learns at a quarter
of the head rate, and the run sees only a few epochs. A gentler decay lets those filters adapt
more, while the head still learns fastest. The longer 7200 s final run sees many more images,
so this test also shows which direction to take there.
"""

import functools
import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "layer-wise LR decay 0.85 per ConvNeXt stage instead of 0.75 on the best recipe (ConvNeXtTiny 160 px, full-res 50% crop, head LN, EMA, 96-view TTA): early stages adapt more to galaxy images"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.85
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
CROP_FRAC = 0.50
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 80
EMA_START_FRAC = 0.5
EMA_WINDOW_FRAC = 0.10
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """PIL image (decoded at full size) -> (INPUT_PX, INPUT_PX, 3) uint8."""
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
    half = side / 2.0
    if angle != 0.0:
        outer = int(math.ceil(side * 1.415)) + 4
        ox0 = int(round(cx - outer / 2.0))
        oy0 = int(round(cy - outer / 2.0))
        patch = img.crop((ox0, oy0, ox0 + outer, oy0 + outer))
        patch = patch.rotate(float(angle), resample=Image.BILINEAR)
        pcx, pcy = cx - ox0, cy - oy0
        out = patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                           box=(pcx - half, pcy - half, pcx + half, pcy + half))
    else:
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


def lr_factor(path):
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
    tvars = list(model.trainable_variables)
    factors = {v.path: lr_factor(v.path) for v in tvars}
    hist = {}
    for f in factors.values():
        hist[round(f, 3)] = hist.get(round(f, 3), 0) + 1
    print("layer-decay factors (factor: n variables):", dict(sorted(hist.items())), flush=True)

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = factors.get(getattr(variable, "path", ""), 1.0)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=masked_mse)

    @functools.partial(jax.jit, donate_argnums=(0,))
    def ema_update(e, w, d):
        return [ei * d + wi.astype(ei.dtype) * (1.0 - d) for ei, wi in zip(e, w)]

    ema = None
    ema_decay = None
    n_steps = 0
    t_first = None
    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        n_steps += 1
        ctx.step(len(x), float(logs["loss"]))
        if n_steps == 1:
            t_first = ctx.time_left()
        if ema is None:
            if frac >= EMA_START_FRAC and n_steps > 2:
                elapsed = max(t_first - ctx.time_left(), 1e-3)
                rate = (n_steps - 1) / elapsed
                total = n_steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
                window = max(20.0, EMA_WINDOW_FRAC * total)
                ema_decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
                ema = [jnp.array(v.value, dtype=jnp.float32) for v in tvars]
                print(f"EMA from step {n_steps}, window {window:.0f} steps", flush=True)
        else:
            ema = ema_update(ema, [v.value for v in tvars], ema_decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)
        ema = None

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        n = len(images)
        total = np.zeros((BATCH, 30), np.float64)
        n_views = 0
        for angle in TTA_ANGLES:
            for scale in TTA_SCALES:
                x = np.stack([preprocess(im, False, angle=angle, scale=scale) for im in images]).astype(np.float32)
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30)
                total += p.sum(0)
                n_views += 8
        return np.clip(total / n_views, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
