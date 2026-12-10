"""Rung: stochastic depth (drop path) on the best ConvNeXtTiny rung.

One named step from the best rung shown (3069516940b1: ConvNeXtTiny, ImageNet weights, tight
50 % central crop decoded at full resolution, 160 px, masked MSE, AdamW with a wall-clock
cosine schedule, 8-view dihedral test-time average). The 2025 baselines of this collection
were trained with "stochastic depth (values per the original papers)". For ConvNeXt-T the
original value is 0.1: the drop rate of each residual block rises linearly from 0 at the first
block to 0.1 at the last of the 18 blocks, and a dropped block passes its input through
unchanged for that sample. At prediction time all blocks are on.

Why this step: the best rung is limited by how many images it can see, not by the network,
so a regulariser that costs no throughput and helps in long fine-tunes is the next rung to
measure. The final run of the best file has 6x the budget (about 30 passes over the data),
where overfitting becomes real and drop path matters most.

How it is built: keras.applications ConvNeXtTiny does not expose the drop path rate. The
generic ConvNeXt builder of the same module does, so the network is built with that builder
(tiny depths and widths, drop_path_rate 0.1, no weights), and the ImageNet weights of
keras.applications ConvNeXtTiny are copied in (the two networks have the same weights in the
same order; drop path layers hold none). The drop path layer is a small local one with its own
seeded random generator, which is what JAX needs inside a compiled training step; it is put in
place of the module's own layer before the network is built.

Everything else is copied verbatim from 3069516940b1.
"""

import inspect
import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop path rising linearly to 0.1 over the 18 blocks) on the best ConvNeXtTiny 160 px tight-crop rung, as in the 2025 baselines; nothing else changed"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 1.5e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.50        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.02       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
WORKERS = 7
STOP_MARGIN = 60
DROP_PATH = 0.1
TINY_DEPTHS = [3, 3, 9, 3]
TINY_DIMS = [96, 192, 384, 768]


def preprocess(img, train, rng=None):
    """PIL image (decoded at full size) -> (INPUT_PX, INPUT_PX, 3) uint8."""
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


def _make_drop_path_class():
    import keras
    from keras import ops

    counter = [0]

    class DropPath(keras.layers.Layer):
        """Per-sample stochastic depth with a seeded generator (usable inside a JAX jit)."""

        def __init__(self, drop_path_rate, **kwargs):
            super().__init__(**kwargs)
            self.drop_path_rate = float(drop_path_rate)
            counter[0] += 1
            self.seed_gen = keras.random.SeedGenerator(1000 + 7919 * counter[0])

        def call(self, x, training=None):
            if not training or self.drop_path_rate <= 0.0:
                return x
            keep = 1.0 - self.drop_path_rate
            shape = (ops.shape(x)[0],) + (1,) * (len(x.shape) - 1)
            u = keras.random.uniform(shape, 0.0, 1.0, seed=self.seed_gen, dtype="float32")
            mask = ops.floor(keep + u) / keep
            return x * ops.cast(mask, x.dtype)

        def get_config(self):
            cfg = super().get_config()
            cfg["drop_path_rate"] = self.drop_path_rate
            return cfg

    return DropPath


def build_backbone():
    """ConvNeXtTiny with drop path, carrying the keras.applications ImageNet weights."""
    import keras
    from keras.src.applications import convnext as cnx

    cnx.StochasticDepth = _make_drop_path_class()

    ref = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)

    params = inspect.signature(cnx.ConvNeXt).parameters
    kwargs = dict(depths=TINY_DEPTHS, projection_dims=TINY_DIMS, drop_path_rate=DROP_PATH,
                  layer_scale_init_value=1e-6, default_size=224, include_preprocessing=True,
                  include_top=False, weights=None, input_shape=(INPUT_PX, INPUT_PX, 3),
                  pooling="avg")
    if "name" in params:
        kwargs["name"] = "convnext_tiny"
    elif "model_name" in params:
        kwargs["model_name"] = "convnext_tiny"
    kwargs = {k: v for k, v in kwargs.items() if k in params}
    net = cnx.ConvNeXt(**kwargs)

    w_ref = ref.get_weights()
    w_net = net.get_weights()
    if len(w_ref) != len(w_net) or any(a.shape != b.shape for a, b in zip(w_ref, w_net)):
        raise RuntimeError("drop-path ConvNeXtTiny does not match the pretrained one: %d vs %d weights"
                           % (len(w_net), len(w_ref)))
    net.set_weights(w_ref)
    n_dp = sum(1 for layer in net.layers if type(layer).__name__ == "DropPath")
    if n_dp == 0:
        raise RuntimeError("no drop path layers were built")
    del ref
    return net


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
    return keras.Model(inp, out, name="convnext_tiny_droppath_votes")


def _dihedral(x):
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        views.append(r)
        views.append(r[:, :, ::-1])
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

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
