"""Rung: stochastic depth (drop_path) on the best ConvNeXtTiny recipe.

Starting point: the best measured recipe (a5a1072f4ece), rebuilt here from the file of
f9fb1a8ae2cb plus the steps measured on top of it:
  * tight central crop (50% of the frame) decoded at FULL resolution and resized to 160 px,
    with full rotations, flips and small shift / scale jitter while training;
  * EMA of the weights, started at half the run, window about 10% of the steps, used for
    prediction (ConvNeXt has no batch norm, so there are no running statistics to average);
  * layer-wise learning-rate decay: head 4e-4, x0.75 per ConvNeXt stage going down
    (stage 3 x0.75 ... stage 0 x0.75^4, stem x0.75^5), via an AdamW subclass that scales the
    learning rate in update_step;
  * masked MSE on vote fractions, sigmoid outputs, 8-view dihedral test-time average.

The ONE new step: stochastic depth on the residual branches of ConvNeXtTiny, rate rising
linearly from 0 to 0.1 over its 18 blocks (the value of the original ConvNeXt-T recipe, and the
recent paper of this data collection trains its baselines with stochastic depth "per the
original papers"). keras.applications.ConvNeXtTiny has no drop-path argument, so the same
network is built with the generic ConvNeXt builder of keras (depths 3/3/9/3, widths
96/192/384/768, drop_path_rate 0.1), and the ImageNet weights of ConvNeXtTiny are copied in
tensor by tensor (the drop-path layers have no weights, so the weight lists are identical).
Drop path is only active while training; prediction runs the full network.

Why: the gap between training and validation error grows with the budget, and the hardest
questions (bulge shape, spiral winding) are the ones a fine-tuned network overfits. Stochastic
depth is the regulariser ConvNeXt was designed with and costs nothing in speed.
"""

import inspect
import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop_path 0.1, linear over the 18 blocks) on the best ConvNeXtTiny recipe: tight 50% full-res crop at 160 px, layer-wise LR decay, EMA from half the run, 8-view TTA"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4          # learning rate of the head; backbone stages get less (layer-wise decay)
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
DROP_PATH = 0.1
CROP_FRAC = 0.5         # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.02       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
EMA_START = 0.5         # fraction of the run after which the weight average starts
EMA_WINDOW_FRAC = 0.1   # averaging window as a fraction of the expected number of steps
WORKERS = 7
STOP_MARGIN = 60        # seconds kept for compiling the prediction step and returning


def preprocess(img, train, rng=None):
    """PIL image -> (INPUT_PX, INPUT_PX, 3) uint8, from a full-resolution decode."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s
    cx = cy = s / 2.0
    if train:
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        big = int(math.ceil(side * 1.45)) + 2
        x0 = int(round(cx - big / 2.0))
        y0 = int(round(cy - big / 2.0))
        region = img.crop((x0, y0, x0 + big, y0 + big))
        lcx, lcy = cx - x0, cy - y0
        region = region.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR,
                               center=(lcx, lcy))
        half = side / 2.0
        out = region.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                            box=(lcx - half, lcy - half, lcx + half, lcy + half))
        x = np.asarray(out, dtype=np.uint8)
        if rng.integers(0, 2):
            x = x[:, ::-1]
        if rng.integers(0, 2):
            x = x[::-1]
        return np.ascontiguousarray(x)
    half = side / 2.0
    out = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                     box=(cx - half, cy - half, cx + half, cy + half))
    return np.ascontiguousarray(np.asarray(out, dtype=np.uint8))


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
    """ConvNeXtTiny with stochastic depth, carrying the ImageNet weights of keras.applications."""
    import keras

    try:
        from keras.src.applications.convnext import ConvNeXt
    except Exception:
        from keras.applications.convnext import ConvNeXt  # fallback if exported publicly

    params = inspect.signature(ConvNeXt).parameters
    kw = dict(depths=[3, 3, 9, 3], projection_dims=[96, 192, 384, 768],
              drop_path_rate=DROP_PATH, layer_scale_init_value=1e-6, default_size=224,
              include_preprocessing=True, include_top=False, weights=None,
              input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    if "name" in params:
        kw["name"] = "convnext_tiny"
    elif "model_name" in params:
        kw["model_name"] = "convnext_tiny"
    kw = {k: v for k, v in kw.items() if k in params}
    backbone = ConvNeXt(**kw)

    pre = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    src = pre.get_weights()
    dst = backbone.weights
    if len(src) == len(dst) and all(tuple(a.shape) == tuple(b.shape) for a, b in zip(src, dst)):
        backbone.set_weights(src)
    else:  # copy layer by layer, matched by name
        by_name = {l.name: l for l in pre.layers}
        for layer in backbone.layers:
            if layer.weights:
                layer.set_weights(by_name[layer.name].get_weights())
    n_sd = sum(1 for l in backbone.layers if "stochastic_depth" in l.name)
    assert n_sd > 0, "no drop-path layers were built"
    del pre
    return backbone


def stage_of(name):
    m = re.search(r"_stage_(\d+)_", name)
    if m:
        return int(m.group(1))
    m = re.search(r"_downsampling_block_(\d+)", name)
    if m:
        return int(m.group(1)) + 1
    if "_stem" in name:
        return -1
    return None


def build_model(answer_means):
    import keras

    backbone = build_backbone()
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_votes"), backbone


def lr_scales(backbone):
    """id(variable) -> learning-rate factor for every trainable backbone variable."""
    scales = {}
    for layer in backbone.layers:
        if not layer.trainable_weights:
            continue
        s = stage_of(layer.name)
        f = LAYER_DECAY ** 5 if s is None else LAYER_DECAY ** (4 - s)
        for v in layer.trainable_weights:
            scales[id(v)] = float(f)
    return scales


def make_optimizer(scales):
    import keras

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = scales.get(id(variable), 1.0)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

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
    model, backbone = build_model(ctx.answer_means)
    opt = make_optimizer(lr_scales(backbone))
    model.compile(optimizer=opt, loss=masked_mse)
    tvars = list(model.trainable_variables)

    def _ema_update(ema, w, m):
        return [e * m + wi.astype(e.dtype) * (1.0 - m) for e, wi in zip(ema, w)]

    ema_update = jax.jit(_ema_update, donate_argnums=(0,))
    ema, m = None, None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    step = 0
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        step += 1
        if frac >= EMA_START:
            w = [v.value for v in tvars]
            if ema is None:
                total = step / max(frac, 1e-3)
                window = max(EMA_WINDOW_FRAC * total, 10.0)
                m = float(np.clip(1.0 - 1.0 / window, 0.9, 0.9999))
                ema = [jnp.array(a, dtype=jnp.float32, copy=True) for a in w]
            else:
                ema = ema_update(ema, w, m)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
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
