"""ConvNeXtTiny (ImageNet) on the current best recipe, plus stochastic depth (drop_path 0.1).

Source of this file: the best file (a5a1072f4ece) was not available to copy. This file rebuilds
it from the measured description: keras.applications ConvNeXtTiny with ImageNet weights at
160 px; a tight central 50% crop (212 px) taken from the full-resolution image and resized to
160 px; full random rotations, flips and small crop jitter; masked MSE on sigmoid outputs; AdamW
with layer-wise LR decay (head 4e-4, x0.75 per ConvNeXt stage, applied by an AdamW subclass that
scales the LR in update_step); an EMA of the trainable weights used at prediction, with a window
of about 10% of the steps. Batch-norm statistics are not averaged, and ConvNeXt has none.

The one new step: stochastic depth. keras.applications.ConvNeXtTiny does not expose
drop_path_rate, so the same network is built through the ConvNeXt constructor with
drop_path_rate=0.1, which rises linearly over the blocks as in the original paper. The ImageNet
weights are then copied over from ConvNeXtTiny(weights="imagenet"). Stochastic-depth layers
carry no weights, so the weight lists line up. The 2025 baseline paper trains its ConvNeXts
with stochastic depth. The table shows the hard questions (bulge shape, winding, arm count)
dominate the error, and those are where a regularised backbone should gain.

Prediction: the EMA weights, with TTA of 4 base angles rotated in PIL (0, 22.5, 45, 67.5
degrees) x 8 dihedral views = 32 views. This is a cheaper form of the dense TTA that was
measured as good on held-out data. All schedules (warm-up, cosine, stop) follow
ctx.time_left(), and the EMA momentum follows the expected step count.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np
from PIL import Image

IDEA = "ConvNeXtTiny best recipe (tight full-res crop 160 px, layer-wise LR decay, weight EMA) + stochastic depth 0.1; 32-view rotation/dihedral TTA"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

PX = 160
CROP = 212            # central 50% of the 424 px image
REGION = 304          # region cut before rotating (>= CROP * sqrt 2)
BATCH = 64
WORKERS = 7
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
DROP_PATH = 0.1
EMA_WINDOW = 0.1      # EMA window as a fraction of the expected steps
WARMUP = 0.05
STOP_MARGIN = 75      # seconds kept for finalising, predict compile and warm-up
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
STEPS_PER_SECOND_GUESS = 11.5


def _region(img, dx=0, dy=0):
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    cx, cy = w // 2 + dx, h // 2 + dy
    r = REGION // 2
    return img.crop((cx - r, cy - r, cx + r, cy + r))


def train_view(img, rng):
    dx, dy = rng.integers(-8, 9, size=2)
    reg = _region(img, int(dx), int(dy))
    reg = reg.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
    half = CROP * float(rng.uniform(0.93, 1.07)) / 2.0
    c = REGION / 2.0
    out = reg.resize((PX, PX), Image.BILINEAR, box=(c - half, c - half, c + half, c + half))
    x = np.asarray(out, dtype=np.uint8)
    if rng.random() < 0.5:
        x = x[:, ::-1]
    return np.ascontiguousarray(x)


def test_view(img, angle):
    reg = _region(img)
    if angle:
        reg = reg.rotate(float(angle), resample=Image.BILINEAR)
    half = CROP / 2.0
    c = REGION / 2.0
    out = reg.resize((PX, PX), Image.BILINEAR, box=(c - half, c - half, c + half, c + half))
    return np.asarray(out, dtype=np.uint8)


# --- loader processes ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([train_view(_SPLIT.image(int(i)), rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=24):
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

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def build_model():
    import inspect

    import keras
    from keras.src.applications import convnext

    pre = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet",
                                           input_shape=(PX, PX, 3), pooling="avg")
    params = inspect.signature(convnext.ConvNeXt).parameters
    kw = dict(depths=[3, 3, 9, 3], projection_dims=[96, 192, 384, 768],
              drop_path_rate=DROP_PATH, layer_scale_init_value=1e-6, default_size=224,
              include_top=False, include_preprocessing=True, weights=None,
              input_shape=(PX, PX, 3), pooling="avg")
    for key in ("name", "model_name"):
        if key in params:
            kw[key] = "convnext_tiny"
    kw = {k: v for k, v in kw.items() if k in params}
    back = convnext.ConvNeXt(**kw)
    back.set_weights(pre.get_weights())
    del pre

    inp = keras.Input((PX, PX, 3))
    f = back(inp)
    f = keras.layers.LayerNormalization(name="head_norm")(f)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32", name="head_out")(f)
    return keras.Model(inp, out, name="convnext_tiny_dp")


def lr_factors(model):
    factors = {}
    for v in model.trainable_variables:
        p = v.path
        m_stage = re.search(r"stage_(\d+)", p)
        m_down = re.search(r"downsampling_(?:block|conv|layernorm)_(\d+)", p)
        if m_stage:
            s = int(m_stage.group(1))
            factors[p] = LAYER_DECAY ** (4 - s)
        elif m_down:
            s = int(m_down.group(1)) + 1
            factors[p] = LAYER_DECAY ** (4 - s)
        elif "stem" in p:
            factors[p] = LAYER_DECAY ** 5
        else:
            factors[p] = 1.0
    return factors


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    model = build_model()
    factors = lr_factors(model)

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def __init__(self, layer_factors, **kw):
            super().__init__(**kw)
            self._layer_factors = layer_factors

        def update_step(self, gradient, variable, learning_rate):
            f = self._layer_factors.get(variable.path, 1.0)
            return super().update_step(gradient, variable, learning_rate * f)

    est_steps = max(200.0, (ctx.time_left() - STOP_MARGIN - 60.0) * STEPS_PER_SECOND_GUESS)
    ema_momentum = float(min(0.9995, max(0.98, 1.0 - 1.0 / (EMA_WINDOW * est_steps))))
    opt = LayerwiseAdamW(factors, learning_rate=1e-6, weight_decay=WEIGHT_DECAY,
                         use_ema=True, ema_momentum=ema_momentum)
    opt.exclude_from_weight_decay(var_names=["bias", "beta", "gamma"])
    model.compile(optimizer=opt, loss=masked_mse)

    # first step (includes the compile) with a tiny LR; the schedule starts after it
    x, y = next(feed)
    model.reset_metrics()
    logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
    ctx.step(len(x), float(logs["loss"]))
    budget = max(1.0, ctx.time_left() - STOP_MARGIN)
    left0 = ctx.time_left()

    while True:
        left = ctx.time_left()
        if left < STOP_MARGIN:
            break
        p = min(1.0, max(0.0, (left0 - left) / budget))
        if p < WARMUP:
            lr = PEAK_LR * max(p / WARMUP, 0.01)
        else:
            lr = PEAK_LR * 0.5 * (1.0 + math.cos(math.pi * (p - WARMUP) / (1.0 - WARMUP)))
        opt.learning_rate.assign(lr)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    opt.finalize_variable_values(model.trainable_variables)  # EMA weights into the model

    def predict(images):
        n = len(images)
        total = np.zeros((BATCH, 30), np.float64)
        for a in TTA_ANGLES:
            v = np.stack([test_view(im, a) for im in images]).astype(np.float32)
            if n < BATCH:
                v = np.concatenate([v, np.zeros((BATCH - n,) + v.shape[1:], np.float32)])
            fl = v[:, :, ::-1]
            views = [np.rot90(v, k, axes=(1, 2)) for k in range(4)] + \
                    [np.rot90(fl, k, axes=(1, 2)) for k in range(4)]
            d = np.ascontiguousarray(np.concatenate(views))
            out = np.asarray(model.predict_on_batch(d), np.float64).reshape(8, BATCH, 30)
            total += out.mean(0)
        return np.clip(total / len(TTA_ANGLES), 0.0, 1.0)[:n]

    blank = [Image.new("RGB", (424, 424)) for _ in range(BATCH)]
    predict(blank)
    predict(blank[:3])

    return {"predict": predict, "model": model}
