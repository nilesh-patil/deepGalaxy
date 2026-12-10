"""Rung: the best recipe with a weaker layer-wise learning-rate decay (0.85 per stage instead of 0.75).

Base: a5a1072f4ece (rebuilt from its description), which is the best rung on the table
(0.1745), with the 96-view dense test-time average that was later measured on it. Its parts
are all kept:
  * ImageNet ConvNeXtTiny (keras.applications) at 160 px with mixed_float16, its own
    preprocessing inside the model (0..255 input). Head: LayerNorm -> Dropout 0.2 -> 30
    sigmoid outputs, float32, with the bias set to the logit of the mean vote fractions.
  * Masked MSE on the vote fractions of asked questions.
  * Loader: 7 spawn workers. The jpeg is decoded at full resolution, then the central 50 %
    crop is taken (scale jitter +-6 %, centre shift +-2 %). A sub-square just large enough is
    cut, rotated by a uniform angle, resized to 160 px, and randomly flipped.
  * AdamW (weight decay 0.05; bias, gamma, beta and layer_scale excluded) with layer-wise
    learning rates looked up by variable path. Peak 4e-4 for the head, short warm-up, then a
    cosine schedule on the wall clock.
  * EMA of the trainable weights from half the run. The window is 10 % of the estimated
    steps. Batch-norm statistics are not averaged (ConvNeXt has none).
  * 96-view TTA: base angles 0/22.5/45/67.5 x crop scales 0.95/1.0/1.05 x 8 dihedral views.

The one step: LAYER_DECAY = 0.85 instead of 0.75. With 0.75 the stem trains at
0.75^5 = 0.24 of the head rate. With 0.85 it trains at 0.44, and stage 0 at 0.52 instead of
0.32. SDSS galaxy images are far from ImageNet: mostly dark sky, smooth light profiles, and
colour that carries physical meaning. So the low-level filters may need more adaptation than
the usual fine-tuning decay allows, and the run sees only a few epochs. The LLRD rung showed
that the head and top stages wanted more learning rate. This rung asks whether the lower
stages do too.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "best recipe (ConvNeXtTiny 160 px tight crop, LLRD, EMA, 96-view TTA) with layer-wise LR decay 0.85 per stage instead of 0.75, so the early stages adapt more to galaxy images"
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
STOP_MARGIN = 85
EMA_START = 0.5
EMA_WINDOW_FRAC = 0.10
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)


def _crop(img, side, cx, cy, angle):
    """Square of the given side around (cx, cy), rotated by angle, resized to INPUT_PX."""
    from PIL import Image

    half = side / 2.0
    if angle == 0.0:
        return img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                          box=(cx - half, cy - half, cx + half, cy + half))
    outer = int(math.ceil(side * 1.415)) + 4
    ox0 = int(round(cx - outer / 2.0))
    oy0 = int(round(cy - outer / 2.0))
    patch = img.crop((ox0, oy0, ox0 + outer, oy0 + outer))
    patch = patch.rotate(float(angle), resample=Image.BILINEAR)
    pcx, pcy = cx - ox0, cy - oy0
    return patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                        box=(pcx - half, pcy - half, pcx + half, pcy + half))


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """PIL image (decoded at full size) -> (INPUT_PX, INPUT_PX, 3) uint8."""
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
    out = _crop(img, side, cx, cy, float(angle))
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
    """Layer-wise LR factor from a variable path (ConvNeXt stages 0..3, head = 1)."""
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
    import functools

    import jax
    import jax.numpy as jnp
    import keras
    from keras import ops

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = lr_factor(str(getattr(variable, "path", variable.name)))
            if f != 1.0:
                learning_rate = ops.multiply(learning_rate, f)
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=masked_mse)

    tv = model.trainable_variables
    n_decayed = sum(1 for v in tv if lr_factor(str(getattr(v, "path", v.name))) < 1.0)
    print(f"layer-wise decay applies to {n_decayed} of {len(tv)} trainable variables", flush=True)

    @functools.partial(jax.jit, donate_argnums=(0,))
    def ema_update(ema, w, d):
        return [e * d + w_.astype(e.dtype) * (1.0 - d) for e, w_ in zip(ema, w)]

    ema = None
    ema_decay = None
    steps = 0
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
        if frac >= EMA_START:
            if ema is None:
                est_total = steps / max(frac, 1e-3)
                window = max(20.0, EMA_WINDOW_FRAC * est_total)
                ema_decay = jnp.float32(1.0 - 1.0 / window)
                ema = [jnp.array(v.value, dtype=jnp.float32, copy=True) for v in tv]
            else:
                ema = ema_update(ema, [v.value for v in tv], ema_decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        imgs = [im.convert("RGB") if im.mode != "RGB" else im for im in images]
        n = len(imgs)
        total = np.zeros((BATCH, 30), np.float64)
        for a in TTA_ANGLES:
            for sc in TTA_SCALES:
                x = np.stack([preprocess(im, False, angle=a, scale=sc) for im in imgs]).astype(np.float32)
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
                total += p.reshape(8, BATCH, 30).sum(0)
        p = total / (8 * len(TTA_ANGLES) * len(TTA_SCALES))
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
