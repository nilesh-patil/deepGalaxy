"""Rung: two views of each galaxy at two scales through one shared ConvNeXtTiny.

One named step from the best rung (3069516940b1): what the network sees. The tight crop (50 %
of the frame) helped, and the worst questions (bulge shape, spiral winding, arm count) depend on
fine structure near the centre. A tighter crop shows more detail but cuts off outer arms and
companions (merger / odd-feature questions). Here each galaxy is shown as two 128 px views:
  * tight: the central 36 % of the frame (about +-1.8 petroR90) decoded at full resolution,
    1.2 native pixels per input pixel,
  * wide: the central 70 % of the frame (about +-3.5 petroR90) from the image reduced 2x.
Both go through the same ImageNet ConvNeXtTiny. The two pooled feature vectors are
concatenated (tight first), so the head knows which scale each came from, then LayerNorm ->
dropout -> 30 sigmoid outputs. Two 128 px views cost about 1.3x one 160 px view.

Each view gets its own random rotation, flips and jitter (the features are pooled, so the views
need not be aligned). At test time the 8 dihedral transforms are applied to both views
together and averaged. Loss (masked MSE), AdamW with the wall-clock cosine schedule unchanged.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "two-scale input: a shared ConvNeXtTiny sees a tight 36% crop at full resolution and a wide 70% view (both 128 px), features concatenated before the head"
CATEGORY = "data"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 1.5e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
TIGHT_FRAC = 0.36       # side of the tight view as a fraction of the full frame (full resolution)
WIDE_FRAC = 0.70        # side of the wide view as a fraction of the frame (image reduced 2x)
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 60


def _flips(x, rng):
    if rng.integers(0, 2):
        x = x[:, ::-1]
    if rng.integers(0, 2):
        x = x[::-1]
    return x


def _tight(img, train, rng):
    from PIL import Image

    s = img.size[0]
    side = TIGHT_FRAC * s
    cx = cy = s / 2.0
    if train:
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        outer = int(math.ceil(side * 1.415)) + 4
        ox0 = int(round(cx - outer / 2.0))
        oy0 = int(round(cy - outer / 2.0))
        patch = img.crop((ox0, oy0, ox0 + outer, oy0 + outer))
        patch = patch.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
        pcx, pcy = cx - ox0, cy - oy0
        half = side / 2.0
        out = patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                           box=(pcx - half, pcy - half, pcx + half, pcy + half))
    else:
        half = side / 2.0
        out = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                         box=(cx - half, cy - half, cx + half, cy + half))
    x = np.asarray(out, dtype=np.uint8)
    return _flips(x, rng) if train else x


def _wide(img, train, rng):
    from PIL import Image

    small = img.reduce(2)
    s = small.size[0]
    side = WIDE_FRAC * s
    cx = cy = s / 2.0
    if train:
        # the rotated square still covers the crop: 0.70 * sqrt(2) / 2 < 0.5 (plus small jitter)
        small = small.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    half = side / 2.0
    out = small.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                       box=(cx - half, cy - half, cx + half, cy + half))
    x = np.asarray(out, dtype=np.uint8)
    return _flips(x, rng) if train else x


def preprocess(img, train, rng=None):
    """PIL image (decoded at full size) -> (2, INPUT_PX, INPUT_PX, 3) uint8: tight view, wide view."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.ascontiguousarray(np.stack([_tight(img, train, rng), _wide(img, train, rng)]))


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
    from keras import ops

    class SplitViews(keras.layers.Layer):
        """(n, 2, P, P, 3) -> (2n, P, P, 3), the two views of a galaxy next to each other."""

        def call(self, x):
            return ops.reshape(x, (-1, INPUT_PX, INPUT_PX, 3))

        def compute_output_shape(self, input_shape):
            return (None, INPUT_PX, INPUT_PX, 3)

    class JoinViews(keras.layers.Layer):
        """(2n, d) -> (n, 2d): [tight features, wide features]."""

        def call(self, f):
            f = ops.cast(f, "float32")
            return ops.reshape(f, (-1, 2 * f.shape[-1]))

        def compute_output_shape(self, input_shape):
            return (None, 2 * input_shape[-1])

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(2, INPUT_PX, INPUT_PX, 3))
    x = SplitViews(dtype="float32", name="split_views")(inp)
    x = backbone(x)
    x = JoinViews(dtype="float32", name="join_views")(x)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_two_scale")


def _dihedral(x):
    """(n, 2, P, P, 3) -> (8n, 2, P, P, 3), the same transform applied to both views."""
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(2, 3))
        views.append(r)
        views.append(r[:, :, :, ::-1])
    return np.ascontiguousarray(np.concatenate(views, axis=0))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=masked_mse)

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    model.predict_on_batch(np.zeros((8 * BATCH, 2, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
