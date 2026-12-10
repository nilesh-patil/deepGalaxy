"""Rung: the best recipe with denser rotation test-time averaging (8 base angles, 192 views).

Base: a5a1072f4ece (ConvNeXtTiny, ImageNet weights, 160 px, tight 50 % central crop decoded at full
resolution, head LayerNorm, layer-wise LR decay, EMA of the weights for prediction), rebuilt from
its description together with the 96-view dense TTA of the best recipe (4 PIL-rotated base angles
0/22.5/45/67.5 x 8 dihedral views x crop scales 0.95/1.0/1.05). That 96-view TTA is the most
reliable lever found so far.

The one step here: test-time base angles every 11.25 degrees (0, 11.25, ..., 78.75) instead of
every 22.5 degrees. Combined with the 8 dihedral views, the prediction now averages over 32
rotation angles instead of 16, at 3 crop scales: 192 views per galaxy. Galaxy morphology has no
preferred orientation, so every rotated view is in distribution: training sees uniform random
angles in 0..360. Training is identical to the base. Prediction cost is estimated at about
10-20 s per 100 images, well under the 60 s limit.

Recipe details (unchanged from the base):
  * Loader: 7 spawn workers, full-resolution decode, crop side 0.50 x frame, +-6 % scale jitter,
    +-2 % centre shift. A sub-square around the crop is rotated by uniform(0, 360) degrees, then
    resized to 160 px, with random h/v flips.
  * Model: keras.applications ConvNeXtTiny (include_preprocessing, avg pool) -> LayerNorm ->
    Dropout 0.2 -> Dense(30, sigmoid). The bias is initialised to the logit of the answer means.
    mixed_float16 precision, with a float32 head.
  * Loss: masked MSE over the asked questions.
  * Optimiser: AdamW (wd 0.05, no decay on bias/gamma/beta/layer_scale), with a per-variable LR
    factor (layer-wise decay 0.75 per ConvNeXt stage, stem 0.75^5, head 1). Peak 4e-4 with a 3 %
    warm-up, then a wall-clock cosine.
  * EMA of the trainable weights from half the run. The window is 10 % of the estimated total
    steps. It runs on the GPU as a jitted, donated update.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "best recipe (ConvNeXtTiny 160 px, full-res 50% crop, layer-wise LR decay, EMA) with test-time rotation base angles every 11.25 instead of 22.5 degrees: 192-view TTA instead of 96"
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
CROP_FRAC = 0.50
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 85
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
    """Layer-wise LR factor from a variable path (ConvNeXt stage / downsampling / stem / head)."""
    m = re.search(r"stage_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - int(m.group(1)))
    m = re.search(r"downsampling_block_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - (int(m.group(1)) + 1))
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
        _factor_cache = {}

        def _factor(self, variable):
            path = str(getattr(variable, "path", None) or variable.name)
            f = self._factor_cache.get(path)
            if f is None:
                f = lr_factor(path)
                self._factor_cache[path] = f
            return f

        def update_step(self, gradient, variable, learning_rate):
            f = self._factor(variable)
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
    import keras
    import jax
    import jax.numpy as jnp

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)
    opt = make_optimizer()
    model.compile(optimizer=opt, loss=masked_mse)

    tv = model.trainable_variables
    try:
        counts = {}
        for v in tv:
            f = lr_factor(str(getattr(v, "path", None) or v.name))
            counts[round(f, 4)] = counts.get(round(f, 4), 0) + 1
        print("layer-wise LR factors (factor: n variables):", sorted(counts.items()))
    except Exception:
        pass

    def _ema_update(ema, weights, d):
        return [e * d + w.astype(e.dtype) * (1.0 - d) for e, w in zip(ema, weights)]

    ema_update = jax.jit(_ema_update, donate_argnums=(0,))

    ema = None
    decay = None
    steps = 0
    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
        steps += 1
        if frac >= EMA_START:
            if ema is None:
                est_total = steps / max(frac, 1e-3)
                window = max(20.0, EMA_WINDOW_FRAC * est_total)
                decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
                ema = [jnp.array(v.value, dtype=jnp.float32, copy=True) for v in tv]
            else:
                ema = ema_update(ema, [v.value for v in tv], decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        imgs = []
        for im in images:
            if im.mode != "RGB":
                im = im.convert("RGB")
            im.load()
            imgs.append(im)
        n = len(imgs)
        acc = np.zeros((BATCH, 30), np.float64)
        n_views = 0
        for a in TTA_ANGLES:
            for sc in TTA_SCALES:
                x = np.stack([preprocess(im, False, angle=a, scale=sc) for im in imgs]).astype(np.float32)
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30)
                acc += p.mean(0)
                n_views += 1
        return np.clip(acc / n_views, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
