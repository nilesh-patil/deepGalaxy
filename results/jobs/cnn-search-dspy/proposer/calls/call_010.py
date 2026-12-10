"""Rung: the best rung (a5a1072f4ece) with a richer test-time augmentation.

One named step, the test-time augmentation. Training is unchanged: ConvNeXtTiny (ImageNet),
tight 50 % crop decoded at full resolution, 160 px, masked MSE, layer-wise learning rates, the
wall-clock cosine schedule and the EMA of the weights.

Before, the prediction was the mean over the 8 dihedral views (rotations by multiples of 90
degrees and flips). Training, however, rotates by any angle and jitters the crop size by +-6 %,
so the network has learnt to be invariant to a much larger group than the one averaged over at
test time. Now each galaxy is cut out at 3 crop sizes (0.95, 1.00, 1.05 x the training crop)
and rotated by 0, 22.5, 45 and 67.5 degrees on the CPU (the same crop-rotate-resize path as the
training loader, so no black corners), and every one of these 12 views is then given the 8
dihedral transforms on the way into the network: 96 views per galaxy, i.e. 32 angles spaced by
11.25 degrees (with flips) at 3 scales. The averaged prediction removes more of the
orientation- and framing-dependent noise of a single pass, which matters most for the
questions whose answers depend on fine structure (arms, bars, bulge).

Prediction cost: 12 calls of the already compiled 512-image prediction step per batch of 64,
about 3 s per 64 galaxies, far inside the 60 s per 100 images allowed.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "test-time average over 96 views (3 crop scales x rotations by 0/22.5/45/67.5 degrees x 8 dihedral views) instead of the 8 dihedral views, on the best ConvNeXtTiny 160 px layer-decay EMA rung"
CATEGORY = "data"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
HEAD_LR = 4e-4
LAYER_DECAY = 0.75
N_STAGES = 4
FALLBACK_MULT = 1.5e-4 / 4e-4    # used for the whole backbone if no stage name is recognised
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.50
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 60
EMA_START = 0.5
EMA_WINDOW = 0.10
EMA_EVERY = 4
TTA_SCALES = (0.95, 1.0, 1.05)
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)


def _rotated_crop(img, cx, cy, side, angle):
    """Square of the given side around (cx, cy), rotated by angle degrees, resized to INPUT_PX."""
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


def preprocess(img, train, rng=None):
    """PIL image (decoded at full size) -> (INPUT_PX, INPUT_PX, 3) uint8."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s
    cx = cy = s / 2.0
    if train:
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        out = _rotated_crop(img, cx, cy, side, float(rng.uniform(0.0, 360.0)))
    else:
        out = _rotated_crop(img, cx, cy, side, 0.0)
    x = np.asarray(out, dtype=np.uint8)
    if train:
        if rng.integers(0, 2):
            x = x[:, ::-1]
        if rng.integers(0, 2):
            x = x[::-1]
    return np.ascontiguousarray(x)


def tta_views(img):
    """PIL image -> list of len(TTA_SCALES) * len(TTA_ANGLES) arrays (INPUT_PX, INPUT_PX, 3) uint8."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    c = s / 2.0
    out = []
    for sc in TTA_SCALES:
        side = CROP_FRAC * s * sc
        for a in TTA_ANGLES:
            out.append(np.asarray(_rotated_crop(img, c, c, side, a), dtype=np.uint8))
    return out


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
    return keras.Model(inp, out, name="convnext_tiny_votes_tta"), backbone


def stage_depth(name):
    """0 = stem, 1..4 = ConvNeXt stages 0..3 (a downsampling block belongs to the stage after it)."""
    if "stem" in name:
        return 0
    m = re.search(r"downsampling_(?:layernorm|conv|block)_(\d+)", name)
    if m:
        return int(m.group(1)) + 2
    m = re.search(r"_stage_(\d+)_", name)
    if m:
        return int(m.group(1)) + 1
    return None


def layer_multipliers(backbone):
    def leaves(layer):
        subs = getattr(layer, "layers", None)
        if subs:
            for s in subs:
                yield from leaves(s)
        else:
            yield layer

    mult = {}
    matched = 0
    for leaf in leaves(backbone):
        depth = stage_depth(leaf.name)
        if depth is None:
            depth = N_STAGES + 1          # the backbone's final norm: head level
        else:
            matched += 1
        for w in leaf.trainable_weights:
            mult[id(w)] = LAYER_DECAY ** (N_STAGES + 1 - depth)
    if matched == 0:
        for k in mult:
            mult[k] = FALLBACK_MULT
    return mult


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

    class LayerwiseAdamW(keras.optimizers.AdamW):
        """AdamW whose learning rate is multiplied per variable (keyed by the variable object)."""

        def __init__(self, lr_mult, **kw):
            super().__init__(**kw)
            self._lr_mult = dict(lr_mult)

        def update_step(self, gradient, variable, learning_rate):
            m = self._lr_mult.get(id(variable), 1.0)
            return super().update_step(gradient, variable, learning_rate * m)

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model, backbone = build_model(ctx.answer_means)
    mult = layer_multipliers(backbone)
    opt = LayerwiseAdamW(mult, learning_rate=HEAD_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=masked_mse)

    @jax.jit
    def ema_update(ema, params, decay):
        return [e * decay + (1.0 - decay) * p.astype(jnp.float32) for e, p in zip(ema, params)]

    tvars = model.trainable_variables
    ema = None
    decay = 0.99
    step = 0
    rate_mark = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = HEAD_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        step += 1
        ctx.step(len(x), float(logs["loss"]))

        if step == 20:
            rate_mark = (ctx.time_left(), step)
        if frac >= EMA_START and step % EMA_EVERY == 0:
            if ema is None:
                total_steps = None
                if rate_mark is not None:
                    dt = rate_mark[0] - ctx.time_left()
                    if dt > 1.0:
                        total_steps = (step - rate_mark[1]) / dt * t_avail
                if total_steps is None:
                    total_steps = 2.0 * step
                decay = 1.0 - EMA_EVERY / max(EMA_WINDOW * total_steps, 10.0 * EMA_EVERY)
                decay = float(min(max(decay, 0.9), 0.9999))
                ema = [jnp.array(v.value, dtype=jnp.float32) for v in tvars]
            else:
                ema = ema_update(ema, [v.value for v in tvars], jnp.float32(decay))
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    n_views = len(TTA_SCALES) * len(TTA_ANGLES)

    def predict(images):
        per_image = [tta_views(im) for im in images]
        n = len(per_image)
        total = np.zeros((BATCH, 30), np.float64)
        for v in range(n_views):
            x = np.stack([views[v] for views in per_image]).astype(np.float32)
            if n < BATCH:
                x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
            p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
            total += p.reshape(8, BATCH, 30).mean(0)
        return np.clip(total / n_views, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
