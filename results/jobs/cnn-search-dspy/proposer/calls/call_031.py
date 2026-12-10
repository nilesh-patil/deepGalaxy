"""Rung: stochastic depth on the current best ConvNeXtTiny recipe.

Starting point. The file of the current best rung (a5a1072f4ece, validation RMSE 0.1745) is not
shown, so it is rebuilt here from its description, on the skeleton of 467285e2dfe6:
  * ImageNet-pretrained ConvNeXtTiny (keras.applications weights), 160 px input.
  * Tight central crop: 50% of the frame (212 px of the 424 px image), decoded at FULL resolution
    and resized to 160 px; training adds a random rotation (0-360 degrees, PIL bilinear on a
    sub-crop just large enough for the rotated box), a small shift and scale jitter and random
    flips. Loader: 7 spawn processes, uint8 batches.
  * Masked MSE on the vote fractions of asked questions, 30 sigmoid outputs with biases at the
    training means, dropout 0.2 before the head.
  * AdamW (weight decay 0.05), batch 64, mixed_float16, float32 output layer, warm-up then cosine
    to zero driven by the wall clock.
  * Layer-wise LR decay: head (and the final layer norm) at 4e-4, x0.75 per ConvNeXt stage going
    down (stage 3 x0.75 ... stage 0 x0.75^4, stem x0.75^5), via an AdamW subclass that scales the
    learning rate in update_step per variable.
  * EMA of the trainable weights on the GPU from half the run, window about 10% of the expected
    steps (set from the measured step rate), used at prediction. ConvNeXt has no batch norm, so
    there are no running statistics to worry about.
  * Prediction: mean over the 8 flips / quarter turns, one compiled batch of 8 x 64.

The one step: stochastic depth (drop path) in the ConvNeXt blocks, rate rising linearly from 0 to
0.1 over the 18 blocks, as in the ConvNeXt-T paper and as the 2025 baselines of this data
collection use ("stochastic depth, values per the original papers"). keras.applications.ConvNeXtTiny
does not expose the rate, so the same network is built with the library's ConvNeXt constructor
(drop_path_rate=0.1, no weights) and the ImageNet weights are copied over layer by layer from a
ConvNeXtTiny(weights="imagenet"); the drop-path layers carry no weights, so the layer lists match
one to one (checked, shapes too). Drop path is off at prediction. The hope: less overfitting of
the many-epoch tight-crop recipe, the gap the EMA and layer decay were already narrowing.
"""

import functools
import inspect
import math
import multiprocessing
import os
import re
import time
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop path 0.1, linear over blocks) on the best ConvNeXtTiny rung (tight 50% full-res crop at 160 px, layer-wise LR decay 0.75, late EMA, masked MSE)"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
DROP_PATH = 0.1
CROP_FRAC = 0.50        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.02       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
EMA_START_FRAC = 0.5    # EMA starts at this fraction of the training time
EMA_WINDOW_FRAC = 0.10  # EMA window as a fraction of the expected number of steps
WORKERS = 7
STOP_MARGIN = 75        # seconds kept for the EMA copy, compiling the prediction step and returning


def preprocess(img, train, rng=None):
    """PIL image -> (INPUT_PX, INPUT_PX, 3) uint8, tight central crop from the full-resolution image."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s
    cx = cy = s / 2.0
    if not train:
        half = side / 2.0
        img = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                         box=(cx - half, cy - half, cx + half, cy + half))
        return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))

    side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
    cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    half = side / 2.0
    r = int(math.ceil(half * 1.415)) + 2          # enough room for the rotated crop box
    icx, icy = int(round(cx)), int(round(cy))
    sub = img.crop((icx - r, icy - r, icx + r, icy + r))
    sub = sub.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
    ox, oy = r + (cx - icx), r + (cy - icy)
    sub = sub.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                     box=(ox - half, oy - half, ox + half, oy + half))
    x = np.asarray(sub, dtype=np.uint8)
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


def build_backbone():
    """ConvNeXtTiny with drop path, carrying the ImageNet weights of keras.applications.ConvNeXtTiny."""
    import keras
    from keras.src.applications import convnext as cnx

    shape = (INPUT_PX, INPUT_PX, 3)
    pre = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet", input_shape=shape,
                                          pooling="avg", include_preprocessing=True)

    params = inspect.signature(cnx.ConvNeXt).parameters
    kw = dict(depths=[3, 3, 9, 3], projection_dims=[96, 192, 384, 768], drop_path_rate=DROP_PATH,
              layer_scale_init_value=1e-6, include_top=False, weights=None, input_shape=shape,
              pooling="avg", include_preprocessing=True)
    for key in ("depths", "projection_dims", "drop_path_rate", "include_top", "weights",
                "include_preprocessing", "pooling", "input_shape"):
        if key not in params:
            raise RuntimeError(f"ConvNeXt constructor lacks argument {key}")
    for key in ("model_name", "name"):
        if key in params:
            kw[key] = "convnext_tiny"
    kw = {k: v for k, v in kw.items() if k in params}
    net = cnx.ConvNeXt(**kw)

    n_sd = sum(1 for l in net.layers if "stochastic_depth" in l.name.lower()
               or type(l).__name__ == "StochasticDepth")
    if n_sd < 17:
        raise RuntimeError(f"expected 18 drop-path layers, found {n_sd}")

    src = [l for l in pre.layers if l.weights]
    dst = [l for l in net.layers if l.weights]
    if len(src) != len(dst):
        raise RuntimeError(f"layer lists differ: {len(src)} vs {len(dst)}")
    for a, b in zip(src, dst):
        wa = a.get_weights()
        if [w.shape for w in wa] != [tuple(w.shape) for w in b.weights]:
            raise RuntimeError(f"shape mismatch at {a.name} / {b.name}")
        b.set_weights(wa)
    del pre
    return net


def layer_multipliers(backbone):
    """variable path -> LR multiplier: x LAYER_DECAY per stage going down from the head."""
    mults = {}
    n_stages = 4
    for layer in backbone.layers:
        name = layer.name
        m = re.search(r"stage_(\d+)", name)
        d = re.search(r"downsampling_block_(\d+)", name)
        if m:
            stage = int(m.group(1))
        elif d:
            stage = int(d.group(1)) + 1
        elif "stem" in name:
            stage = -1
        else:
            continue  # input, preprocessing, pooling, final layer norm: head rate
        mult = LAYER_DECAY ** (n_stages - stage)
        for v in layer.trainable_weights:
            mults[v.path] = mult
    return mults


def build_model(answer_means):
    import keras

    backbone = build_backbone()
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_sd_gal"), backbone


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
    model, backbone = build_model(ctx.answer_means)
    mults = layer_multipliers(backbone)
    n_scaled = sum(1 for v in model.trainable_variables if mults.get(v.path, 1.0) != 1.0)
    if n_scaled < len(model.trainable_variables) // 2:
        raise RuntimeError(f"layer decay reaches only {n_scaled} of {len(model.trainable_variables)} variables")

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def __init__(self, multipliers, **kwargs):
            super().__init__(**kwargs)
            self._lr_mults = multipliers

        def update_step(self, gradient, variable, learning_rate):
            m = self._lr_mults.get(variable.path, 1.0)
            if m != 1.0:
                learning_rate = learning_rate * m
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerwiseAdamW(mults, learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    model.compile(optimizer=opt, loss=masked_mse)

    @functools.partial(jax.jit, donate_argnums=(0,))
    def ema_update(ema, params, m):
        return [e * m + p.astype(e.dtype) * (1.0 - m) for e, p in zip(ema, params)]

    tv = model.trainable_variables
    ema = None
    ema_m = None
    steps = 0
    t_first = None
    steps_at_first = 0

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        steps += 1
        ctx.step(len(x), float(logs["loss"]))
        if t_first is None:
            t_first = time.time()
            steps_at_first = steps
            continue

        if ema is None and frac >= EMA_START_FRAC:
            elapsed = max(time.time() - t_first, 1e-3)
            rate = max(steps - steps_at_first, 1) / elapsed
            remaining = rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
            window = max(EMA_WINDOW_FRAC * (steps + remaining), 10.0)
            ema_m = jnp.asarray(min(max(1.0 - 1.0 / window, 0.9), 0.9999), jnp.float32)
            ema = [jnp.array(v.value, copy=True) for v in tv]
        elif ema is not None:
            ema = ema_update(ema, [v.value for v in tv], ema_m)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
