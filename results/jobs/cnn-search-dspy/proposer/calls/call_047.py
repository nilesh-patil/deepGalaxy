"""Rung: stochastic depth on the best ConvNeXtTiny recipe.

Starting point (a5a1072f4ece plus its dense test-time augmentation, both measured): ImageNet ConvNeXtTiny
(keras.applications) at 160 px; a tight central crop (50% of the frame) decoded at FULL resolution and
resized to 160 px; full random rotations, flips, a little shift and scale jitter; masked MSE on sigmoid
outputs; AdamW with weight decay 0.05 and layer-wise learning-rate decay (head 4e-4, x0.75 per ConvNeXt
stage, stem lowest); warm-up then a cosine decay driven by the wall clock; an EMA of the trainable
weights from half the run with a window of about 10% of the steps, used at prediction; dense TTA
(4 PIL base angles 0/22.5/45/67.5 x 8 dihedral views x crop scales 0.95/1.0/1.05 = 96 views).
That file is not shown, so it is rebuilt here from its description.

The ONE new step: stochastic depth (drop path) in every ConvNeXt block, rate rising linearly from 0
in the first block to 0.1 in the last (the value of the original ConvNeXt-T recipe, and what the
recent baseline paper of this collection used). keras.applications.ConvNeXtTiny builds its blocks
with drop_path_rate 0, which leaves a linear "identity" Activation on each residual branch. The
backbone is cloned with keras.models.clone_model: every other layer is reused as it is (so the
ImageNet weights are shared, nothing is copied), and each of those 18 identity layers is replaced
by a DropPath layer that drops the whole residual branch per sample during training and is the
identity at prediction time. Why: ConvNeXtTiny reaches a low training loss fast here; at 7200 s the
final run sees about 30 epochs and the larger models already overfit (ConvNeXtSmall was no better),
so a regulariser that the architecture was designed with should help most where it counts.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "ConvNeXtTiny best recipe (tight full-res crop, layer-wise LR decay, EMA, dense 96-view TTA) plus stochastic depth: drop path rising linearly to 0.1 over the 18 blocks"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4          # head learning rate
LAYER_DECAY = 0.75      # per ConvNeXt stage going down from the head
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
DROP_PATH_MAX = 0.1     # stochastic depth rate of the last block, linear from 0 in the first
CROP_FRAC = 0.5         # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.03
SCALE_JITTER = 0.06
EMA_START = 0.5         # fraction of the run after which the weight average starts
EMA_WINDOW = 0.10       # averaging window as a fraction of the estimated number of steps
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)
WORKERS = 7
STOP_MARGIN = 75        # seconds kept for the EMA swap, compiling the prediction step and returning
SQRT2 = math.sqrt(2.0)


def _rgb(img):
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _rotated_patch(img, angle, reach):
    """Central patch big enough to hold a rotated crop of radius ``reach``, rotated by ``angle``."""
    from PIL import Image

    s = img.size[0]
    c = s // 2
    hb = int(math.ceil(reach)) + 2
    sub = img.crop((c - hb, c - hb, c + hb, c + hb))
    if angle:
        sub = sub.rotate(float(angle), resample=Image.BILINEAR)
    return sub, float(hb)


def _resize_box(sub, centre_x, centre_y, side):
    from PIL import Image

    half = side / 2.0
    box = (centre_x - half, centre_y - half, centre_x + half, centre_y + half)
    return np.asarray(sub.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=box), dtype=np.uint8)


def train_view(img, rng):
    img = _rgb(img)
    s = img.size[0]
    side = CROP_FRAC * s * (1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER)))
    dx = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    dy = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    reach = side / 2.0 * SQRT2 + abs(dx) + abs(dy)
    sub, hb = _rotated_patch(img, rng.uniform(0.0, 360.0), reach)
    x = _resize_box(sub, hb + dx, hb + dy, side)
    if rng.integers(0, 2):
        x = x[:, ::-1]
    if rng.integers(0, 2):
        x = x[::-1]
    return np.ascontiguousarray(x)


def test_views(img, angle):
    """The crop-scale views of one image at one base angle, (len(TTA_SCALES), P, P, 3) uint8."""
    s = img.size[0]
    reach = CROP_FRAC * s * max(TTA_SCALES) / 2.0 * SQRT2
    sub, hb = _rotated_patch(img, angle, reach)
    return [_resize_box(sub, hb, hb, CROP_FRAC * s * sc) for sc in TTA_SCALES]


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([train_view(_SPLIT.image(int(i)), rng) for i in rows])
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


def _make_drop_path_class():
    import keras
    from keras import ops

    class DropPath(keras.layers.Layer):
        """Stochastic depth: drop the whole residual branch per sample while training."""

        def __init__(self, rate, seed=None, **kwargs):
            super().__init__(**kwargs)
            self.rate = float(rate)
            self.seed_gen = keras.random.SeedGenerator(seed)

        def call(self, x, training=None):
            if not training or self.rate <= 0.0:
                return x
            keep = 1.0 - self.rate
            shape = (ops.shape(x)[0],) + (1,) * (len(x.shape) - 1)
            u = keras.random.uniform(shape, seed=self.seed_gen, dtype="float32")
            mask = ops.cast(ops.floor(keep + u), x.dtype)
            return x * mask / ops.cast(keep, x.dtype)

        def compute_output_shape(self, input_shape):
            return input_shape

        def get_config(self):
            cfg = super().get_config()
            cfg.update({"rate": self.rate})
            return cfg

    return DropPath


def build_model(answer_means):
    import keras

    base = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)

    ident = [l.name for l in base.layers
             if isinstance(l, keras.layers.Activation) and l.name.endswith("_identity") and "block" in l.name]
    if not ident:
        raise RuntimeError("no residual identity layers found in ConvNeXtTiny")
    n_blocks = len(ident)
    rate_of = {name: DROP_PATH_MAX * i / max(n_blocks - 1, 1) for i, name in enumerate(ident)}
    DropPath = _make_drop_path_class()

    def clone_fn(layer):
        if layer.name in rate_of:
            return DropPath(rate_of[layer.name], seed=len(layer.name) * 7919 + int(1000 * rate_of[layer.name]),
                            name=layer.name.replace("_identity", "_drop_path"))
        return layer  # shared: keeps the ImageNet weights

    backbone = keras.models.clone_model(base, clone_function=clone_fn)
    print(f"drop path in {n_blocks} blocks, rates 0 .. {DROP_PATH_MAX}", flush=True)

    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_droppath_gz")


def _lr_scale(path):
    m = re.search(r"downsampling_block_(\d+)", path)
    if m:
        stage = int(m.group(1)) + 1
    else:
        m = re.search(r"stage_(\d+)", path)
        if m:
            stage = int(m.group(1))
        elif "stem" in path:
            stage = -1
        else:
            return 1.0
    return LAYER_DECAY ** (4 - stage)


def _make_optimizer(model):
    import keras
    from keras import ops

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            s = self._scale_by_path.get(variable.path, 1.0)
            if s != 1.0:
                learning_rate = ops.multiply(learning_rate, s)
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerwiseAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    opt._scale_by_path = {v.path: _lr_scale(v.path) for v in model.trainable_variables}
    counts = {}
    for s in opt._scale_by_path.values():
        counts[round(s, 4)] = counts.get(round(s, 4), 0) + 1
    print("layer-wise LR scales (scale: n variables):", dict(sorted(counts.items())), flush=True)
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
    model = build_model(ctx.answer_means)
    opt = _make_optimizer(model)
    model.compile(optimizer=opt, loss=masked_mse)

    tvars = model.trainable_variables
    ema_fn = jax.jit(lambda e, w, d: [ei * d + wi.astype(ei.dtype) * (1.0 - d) for ei, wi in zip(e, w)],
                     donate_argnums=(0,))
    ema, decay = None, None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    steps = 0
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        steps += 1
        ctx.step(len(x), float(logs["loss"]))
        if ema is None:
            if frac >= EMA_START:
                est_total = steps / max(frac, 1e-3)
                window = max(EMA_WINDOW * est_total, 10.0)
                decay = jnp.float32(1.0 - 1.0 / window)
                ema = [jnp.array(v.value, copy=True) for v in tvars]
                print(f"EMA from step {steps}, window {window:.0f} steps", flush=True)
        else:
            ema = ema_fn(ema, [v.value for v in tvars], decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    n_views = len(TTA_ANGLES) * len(TTA_SCALES)
    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        n = len(images)
        groups = [[] for _ in range(n_views)]
        for im in images:
            im = _rgb(im)
            g = 0
            for ang in TTA_ANGLES:
                for v in test_views(im, ang):
                    groups[g].append(v)
                    g += 1
        total = np.zeros((BATCH, 30), np.float64)
        for grp in groups:
            x = np.stack(grp).astype(np.float32)
            if n < BATCH:  # one fixed shape, so the prediction step is compiled once
                x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
            p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
            total += p.reshape(8, BATCH, 30).sum(0)
        p = total / (8 * n_views)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
