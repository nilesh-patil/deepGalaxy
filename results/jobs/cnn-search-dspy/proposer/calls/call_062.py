"""Rung: denser test-time rotation averaging, 8 base angles (192 views) instead of 4 (96 views).

Base: candidate a5a1072f4ece, rebuilt from its description, together with the dense TTA of its
follow-up rung. That rung is a5a1072f4ece plus 96-view TTA and scored held-out 0.1784.

What is kept from that recipe:
  * ImageNet ConvNeXtTiny (keras.applications) at 160 px. It takes 0..255 input because
    include_preprocessing is on. Head: LayerNorm -> Dropout 0.2 -> 30 sigmoid outputs, with the
    bias set to the logit of the mean answer fractions. mixed_float16, output layer float32.
  * Masked MSE on the vote fractions of asked questions.
  * Loader: 7 spawn workers. Each image is decoded at full resolution. The crop is the central
    50 % of the frame with +-6 % scale jitter and a +-2 % centre shift. A sub-square just large
    enough is cut around the centre and rotated by a uniform 0-360 degree angle (BILINEAR), the
    crop is resized to 160 px, and random h/v flips are applied.
  * AdamW (weight decay 0.05, no decay on bias/gamma/beta/layer_scale) with layer-wise LR decay:
    the head gets 1, ConvNeXt stage s gets 0.75^(4-s), downsampling block d gets
    0.75^(4-(d+1)) and the stem gets 0.75^5. Peak LR 4e-4. The schedule runs on the wall clock:
    3 % warm-up, then cosine to zero at the stop margin.
  * EMA of the trainable weights on the GPU, never of normalisation statistics. It starts at half
    the run, and its window is 10 % of the estimated total steps, from the measured step rate.
    The EMA weights are used for prediction.
  * Crop scales 0.95 / 1.0 / 1.05 at test time, each combined with the 8 dihedral views.

The one step: the PIL-rotated base angles at test time go from (0, 22.5, 45, 67.5) to every
11.25 degrees (0 ... 78.75). Combined with the four rot90 views, the prediction is an average
over orientations every 11.25 degrees instead of every 22.5. That gives 8 x 3 x 8 = 192 views per
galaxy. Galaxy morphology has no preferred orientation, and dense in-distribution TTA has been the
most reliable lever so far. This tests whether the orientation average is already saturated at
22.5 degrees. The cost is only at prediction time. It is estimated at about 20 s per 100 images,
under the 60 s limit, and the predict step still compiles one shape (512 images). Training is
identical to the 96-view rung.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "best ConvNeXtTiny recipe (tight full-res crop, layer-wise LR decay, EMA) with test-time rotations every 11.25 degrees (8 angles x 3 scales x 8 dihedral = 192 views) instead of every 22.5 degrees (96 views)"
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
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 80
EMA_START_FRAC = 0.5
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
        hw = half * 1.415 + 2.0
        ox0 = int(math.floor(cx - hw))
        oy0 = int(math.floor(cy - hw))
        outer = int(math.ceil(2.0 * hw)) + 2
        patch = img.crop((ox0, oy0, ox0 + outer, oy0 + outer))
        bx, by = cx - ox0, cy - oy0
        patch = patch.rotate(float(angle), resample=Image.BILINEAR, center=(bx, by))
        src = patch
    else:
        src, bx, by = img, cx, cy
    out = src.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                     box=(bx - half, by - half, bx + half, by + half))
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
    from keras import ops

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def __init__(self, **kw):
            super().__init__(**kw)
            self._factor_cache = {}

        def _factor(self, variable):
            key = getattr(variable, "path", None) or variable.name
            f = self._factor_cache.get(key)
            if f is None:
                f = lr_factor(key)
                self._factor_cache[key] = f
            return f

        def update_step(self, gradient, variable, learning_rate):
            f = self._factor(variable)
            if f != 1.0:
                learning_rate = ops.multiply(learning_rate, f)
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
    opt = make_optimizer()
    model.compile(optimizer=opt, loss=masked_mse)

    tv = model.trainable_variables
    try:
        n_dec = sum(1 for v in tv if lr_factor(getattr(v, "path", v.name)) != 1.0)
        print(f"layer-wise decay applies to {n_dec} of {len(tv)} trainable variables", flush=True)
    except Exception:
        pass

    def _ema_step(ema, weights, decay):
        return [e * decay + w.astype(e.dtype) * (1.0 - decay) for e, w in zip(ema, weights)]

    ema_update = jax.jit(_ema_step, donate_argnums=(0,))

    ema = None
    ema_decay = None
    n_steps = 0
    t_first = None
    steps_at_first = 0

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
        if t_first is None:
            t_first = time.time()
            steps_at_first = n_steps

        if ema is None and frac >= EMA_START_FRAC:
            elapsed = max(time.time() - t_first, 1e-3)
            rate = max(n_steps - steps_at_first, 1) / elapsed
            est_total = n_steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
            window = max(20.0, EMA_WINDOW_FRAC * est_total)
            ema_decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
            ema = [jnp.array(v.value, copy=True) for v in tv]
            print(f"EMA from step {n_steps}, window {window:.0f} steps (est. total {est_total:.0f})", flush=True)
        elif ema is not None:
            ema = ema_update(ema, [v.value for v in tv], ema_decay)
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
