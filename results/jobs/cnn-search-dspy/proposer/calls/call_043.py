"""Rung: stochastic depth (drop path 0.1) on the best ConvNeXtTiny recipe.

One named step from the current best rung (a5a1072f4ece: ImageNet ConvNeXtTiny at 160 px, tight
central 50% crop decoded at full resolution, masked MSE with sigmoid outputs, AdamW with layer-wise
learning-rate decay, EMA of the weights from half the run, 8 dihedral views at prediction). The
added step is stochastic depth. Every ConvNeXt block's residual branch is dropped per sample during
training with a rate that rises linearly from 0 (first block) to 0.1 (last block). That is the
setting of the original ConvNeXt-T recipe, and the 2025 baselines of this data collection use it too.
The motivation is that the run sees each galaxy only about 5 times, the model is 28M parameters,
and the held-out error sits above the 300-galaxy validation error. A regulariser that costs almost
no throughput should help it generalise.

How it is built. keras.applications.ConvNeXtTiny does not expose drop_path_rate. So the generic
ConvNeXt builder of the same module is called with the Tiny depths and widths and
drop_path_rate=0.1. Its StochasticDepth layer draws unseeded random numbers, which a jitted JAX
step does not allow, so it is replaced by an equivalent layer that holds its own SeedGenerator
before the model is built. The ImageNet weights are taken from keras.applications.ConvNeXtTiny
(loaded by name) and copied over, shape by shape. The drop-path layers have no weights, so the two
models have identical weight lists. The file checks that drop-path layers were actually inserted.

Everything else is the recipe of the best rung:
  * loader: 7 spawn processes, full-resolution jpeg decode, central crop of 50% of the frame
    (212 px) with small shift and scale jitter, random rotation 0-360 degrees (a slightly larger
    patch is rotated first so the corners stay filled), resize to 160 px, random flips, uint8.
  * ConvNeXt does its own input scaling (include_preprocessing, 0..255 input).
  * head: global average pool + layer norm (from the backbone), dropout 0.2, 30 sigmoid outputs
    in float32 with biases at the logit of the training mean of each answer.
  * loss: mean squared error over the cells that have a target.
  * AdamW, weight decay 0.05, batch 64, mixed_float16. Head peak LR 4e-4, x0.75 per ConvNeXt
    stage going down (stem 0.75^5). A subclass of AdamW scales the learning rate per variable in
    update_step. Warm-up of 3%, then cosine to zero, all driven by the wall clock.
  * EMA of the trainable weights on the GPU from half the run. The window is about 10% of the
    expected number of steps, estimated from the measured step rate. ConvNeXt has no batch-norm
    statistics, so nothing else needs averaging.
  * prediction: EMA weights, dropout off, mean over the 8 flips and quarter turns (one compiled
    batch of 8 x 64), warmed up before returning.
"""

import inspect
import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop path rising to 0.1) on the best ConvNeXtTiny recipe (tight full-res 50% crop at 160 px, layer-wise LR decay, weight EMA, masked MSE)"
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
EMA_START = 0.5         # fraction of the run after which the weight EMA starts
EMA_WINDOW = 0.10       # EMA window as a fraction of the expected number of steps
WORKERS = 7
STOP_MARGIN = 60        # seconds kept for compiling the prediction step and returning


def preprocess(img, train, rng=None):
    """PIL image -> (INPUT_PX, INPUT_PX, 3) uint8, decoded at full resolution."""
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
        big = int(math.ceil(side * 1.45)) + 4
        bx0 = int(math.floor(cx - big / 2.0))
        by0 = int(math.floor(cy - big / 2.0))
        patch = img.crop((bx0, by0, bx0 + big, by0 + big))
        pcx, pcy = cx - bx0, cy - by0
        patch = patch.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR, center=(pcx, pcy))
        half = side / 2.0
        img = patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                           box=(pcx - half, pcy - half, pcx + half, pcy + half))
    else:
        half = side / 2.0
        img = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                         box=(cx - half, cy - half, cx + half, cy + half))
    x = np.asarray(img, dtype=np.uint8)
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


def _make_drop_path_class(keras):
    from keras import ops

    counter = [0]

    class SeededDropPath(keras.layers.Layer):
        """Per-sample drop of a residual branch, with its own seed generator (jit-safe)."""

        def __init__(self, drop_path_rate, **kwargs):
            super().__init__(**kwargs)
            self.drop_path_rate = float(drop_path_rate)
            counter[0] += 1
            self.seed_generator = keras.random.SeedGenerator(1000 + counter[0])

        def call(self, x, training=None):
            if training and self.drop_path_rate > 0.0:
                keep = 1.0 - self.drop_path_rate
                shape = (ops.shape(x)[0],) + (1,) * (len(x.shape) - 1)
                r = keras.random.uniform(shape, seed=self.seed_generator, dtype="float32")
                r = ops.cast(ops.floor(keep + r), x.dtype)
                return x / ops.cast(keep, x.dtype) * r
            return x

        def get_config(self):
            cfg = super().get_config()
            cfg["drop_path_rate"] = self.drop_path_rate
            return cfg

    return SeededDropPath


def _all_layers(model):
    if hasattr(model, "_flatten_layers"):
        return list(model._flatten_layers(include_self=False, recursive=True))
    return list(model.layers)


def build_backbone(keras):
    import keras.src.applications.convnext as cnx

    shape = (INPUT_PX, INPUT_PX, 3)
    ref = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet", input_shape=shape,
                                          pooling="avg", include_preprocessing=True)

    drop_cls = _make_drop_path_class(keras)
    cnx.StochasticDepth = drop_cls
    params = inspect.signature(cnx.ConvNeXt).parameters
    kw = dict(depths=[3, 3, 9, 3], projection_dims=[96, 192, 384, 768], drop_path_rate=DROP_PATH,
              layer_scale_init_value=1e-6, default_size=224, include_preprocessing=True,
              include_top=False, weights=None, input_shape=shape, pooling="avg")
    if "name" in params:
        kw["name"] = "convnext_tiny"
    elif "model_name" in params:
        kw["model_name"] = "convnext_tiny"
    kw = {k: v for k, v in kw.items() if k in params}
    net = cnx.ConvNeXt(**kw)

    n_drop = sum(isinstance(l, drop_cls) for l in _all_layers(net))
    if n_drop == 0:
        raise RuntimeError("no drop-path layers were inserted")
    src, dst = ref.get_weights(), net.get_weights()
    if len(src) != len(dst) or any(a.shape != b.shape for a, b in zip(src, dst)):
        raise RuntimeError("weight lists of the two ConvNeXtTiny builds differ")
    net.set_weights(src)
    del ref
    return net


def build_model(keras, answer_means):
    backbone = build_backbone(keras)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_dp_gz")


def _vkey(v):
    return getattr(v, "path", None) or v.name


def layer_factors(model):
    """Learning-rate factor per trainable variable: head 1, stage s 0.75^(4-s), stem 0.75^5."""
    out = {}
    for v in model.trainable_variables:
        key = _vkey(v)
        f = 1.0
        m = re.search(r"stage_(\d)", key)
        d = re.search(r"downsampling_(?:block|layernorm|conv)_(\d)", key)
        if m:
            f = LAYER_DECAY ** (4 - int(m.group(1)))
        elif d:
            f = LAYER_DECAY ** (4 - (int(d.group(1)) + 1))
        elif "stem" in key:
            f = LAYER_DECAY ** 5
        out[key] = f
    return out


def make_optimizer(keras, factors):
    class LayerwiseAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = factors.get(_vkey(variable), 1.0)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    return LayerwiseAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)


def _dihedral(x):
    """(n, h, w, c) -> (8n, h, w, c): the 8 flips / quarter turns of a square image."""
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
    model = build_model(keras, ctx.answer_means)
    opt = make_optimizer(keras, layer_factors(model))
    model.compile(optimizer=opt, loss=masked_mse)

    @jax.jit
    def ema_update(ema, w, d):
        return [d * e + (1.0 - d) * x for e, x in zip(ema, w)]

    tv = model.trainable_variables
    ema = None
    ema_decay = None
    steps = 0
    loop_t0 = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
        steps += 1
        if steps == 2:
            loop_t0, loop_s0 = time.time(), steps  # rate measured after the compile
        if ema is None and frac >= EMA_START and loop_t0 is not None and steps > loop_s0 + 5:
            rate = (steps - loop_s0) / max(time.time() - loop_t0, 1e-3)
            total = steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
            window = max(EMA_WINDOW * total, 10.0)
            ema_decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
            ema = [jnp.array(v.value) for v in tv]
        elif ema is not None:
            ema = ema_update(ema, [v.value for v in tv], ema_decay)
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
