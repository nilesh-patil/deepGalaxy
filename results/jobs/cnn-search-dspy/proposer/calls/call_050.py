"""Rung: denser in-distribution test-time augmentation on the best recipe. Its base is a5a1072f4ece,
rebuilt from its description together with its 96-view dense TTA (held-out 0.1784).

ONE step from that recipe. The test-time average uses 8 PIL-rotated base angles instead of 4.
The base angles are every 11.25 degrees: 0, 11.25, ... 78.75. Each angle is combined with the 8
dihedral views and the crop scales 0.95 / 1.0 / 1.05, which gives 192 views per galaxy instead
of 96. Training is unchanged.

Why this step: dense in-distribution TTA has been the most reliable lever found so far. The
network was trained on rotations drawn uniformly from 0..360 degrees, so the true prediction is
an average over all angles. With 4 base angles times the quarter turns, that average is sampled
every 22.5 degrees. With 8 base angles it is sampled every 11.25 degrees, which further reduces
the variance of the prediction at no training cost. Prediction time stays well under the limit:
about 24 calls of 512 views per 64 galaxies. The crops are cut in a thread pool, one galaxy per
thread.

Rebuilt recipe, kept in full:
  * keras.applications ConvNeXtTiny, ImageNet weights, at 160 px with include_preprocessing.
    The input is 0..255 RGB. The head is pool -> LayerNorm (float32) -> Dropout 0.2 -> Dense 30
    sigmoid (float32), with the bias set to the logit of the training answer means. Training
    uses mixed_float16.
  * Masked MSE on the vote fractions of asked questions.
  * Loader: 7 spawn workers. Each image is decoded at full resolution (no draft mode). The crop
    side is 50% of the frame with +-6% scale jitter and a +-3% centre shift. A sub-square just
    large enough is cut and rotated by uniform(0, 360) degrees (bilinear), the box is resized to
    160 px, then random h/v flips are applied.
  * AdamW with weight decay 0.05 (no decay on bias / gamma / beta / layer_scale). Layer-wise LR
    decay: the head gets x1, stage s gets 0.75^(4-s), downsampling block d gets 0.75^(4-(d+1))
    and the stem gets 0.75^5. The peak LR is 4e-4, with a wall-clock warm-up (3%) and cosine.
  * EMA of the trainable weights (jitted, donated buffers) from half the run. Its window is 10% of
    the estimated total steps, using the measured step rate. Batch-norm-style statistics are
    never averaged (ConvNeXt has none).
"""

import math
import multiprocessing
import os
import re
import time
from collections import deque

import numpy as np

IDEA = "best ConvNeXtTiny recipe with denser TTA: 8 base angles every 11.25 deg x 8 dihedral x 3 crop scales (192 views) instead of 96"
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
CROP_FRAC = 0.50        # side of the crop as a fraction of the full frame
SHIFT_FRAC = 0.03       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
WORKERS = 7
STOP_MARGIN = 85        # seconds kept for compiling the prediction step and returning
EMA_START = 0.5
EMA_WINDOW_FRAC = 0.10
TTA_ANGLES = tuple(11.25 * k for k in range(8))
TTA_SCALES = (0.95, 1.0, 1.05)


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """PIL image -> (INPUT_PX, INPUT_PX, 3) uint8, decoded at full resolution."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    side = CROP_FRAC * s * scale
    dx = dy = 0.0
    if train:
        angle = float(rng.uniform(0.0, 360.0))
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        dx = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        dy = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    half = side / 2.0
    big = int(math.ceil((half + max(abs(dx), abs(dy))) * 1.4143)) + 2
    big = min(big, s // 2)
    c0x, c0y = w // 2, h // 2
    sub = img.crop((c0x - big, c0y - big, c0x + big, c0y + big))
    if angle:
        sub = sub.rotate(float(angle), resample=Image.BILINEAR)
    cx, cy = big + dx, big + dy
    box = (cx - half, cy - half, cx + half, cy + half)
    out = sub.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=box)
    x = np.asarray(out, dtype=np.uint8)
    if train:
        if rng.integers(0, 2):
            x = x[:, ::-1]
        if rng.integers(0, 2):
            x = x[::-1]
    return np.ascontiguousarray(x)


def tta_crops(img):
    """All (angle, scale) crops of one galaxy: (len(TTA_ANGLES) * len(TTA_SCALES), px, px, 3) uint8."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.load()
    return np.stack([preprocess(img, False, angle=a, scale=sc) for a in TTA_ANGLES for sc in TTA_SCALES])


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
    return keras.Model(inp, out, name="convnext_tiny_votes"), backbone


def layer_factor(name):
    """LR factor of a ConvNeXt layer, from its name (None when the name is not recognised)."""
    m = re.search(r"downsampling_block_(\d+)", name)
    if m:
        return LAYER_DECAY ** (4 - (int(m.group(1)) + 1))
    m = re.search(r"stage_(\d+)", name)
    if m:
        return LAYER_DECAY ** (4 - int(m.group(1)))
    if "stem" in name:
        return LAYER_DECAY ** 5
    return None


def make_optimizer(backbone):
    import keras

    by_id, by_path = {}, {}
    matched = unmatched = 0
    for layer in backbone.layers:
        f = layer_factor(layer.name)
        for v in layer.trainable_weights:
            if f is None:
                f_v = LAYER_DECAY ** 5   # an unnamed backbone layer: treat it as early
                unmatched += 1
            else:
                f_v = f
                matched += 1
            by_id[id(v)] = f_v
            by_path[v.path] = f_v
    print(f"layer-wise LR: {matched} backbone variables matched, {unmatched} unmatched", flush=True)

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = by_id.get(id(variable))
            if f is None:
                f = by_path.get(getattr(variable, "path", ""), 1.0)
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
    opt = make_optimizer(backbone)
    model.compile(optimizer=opt, loss=masked_mse)

    def _ema_update(ema, w, d):
        return [e * d + x * (1.0 - d) for e, x in zip(ema, w)]

    ema_update = jax.jit(_ema_update, donate_argnums=(0,))

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    steps = 0
    t_first = None
    ema = None
    decay = None
    tv = None
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        steps += 1
        ctx.step(len(x), float(logs["loss"]))
        if t_first is None:
            t_first = time.time()
            tv = list(model.trainable_variables)
            continue
        if ema is None:
            if frac >= EMA_START:
                rate = (steps - 1) / max(time.time() - t_first, 1e-3)
                remaining = rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
                window = max(20.0, EMA_WINDOW_FRAC * (steps + remaining))
                decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
                ema = [jnp.copy(v.value) for v in tv]
                print(f"EMA from step {steps}, window {window:.0f}", flush=True)
        else:
            ema = ema_update(ema, [v.value for v in tv], decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    from concurrent.futures import ThreadPoolExecutor

    threads = ThreadPoolExecutor(8)
    n_views = len(TTA_ANGLES) * len(TTA_SCALES)

    def predict(images):
        crops = np.stack(list(threads.map(tta_crops, images)))  # (n, views, px, px, 3)
        n = len(crops)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            crops = np.concatenate([crops, np.zeros((BATCH - n,) + crops.shape[1:], np.uint8)])
        total = np.zeros((BATCH, 30), np.float64)
        for j in range(n_views):
            xb = _dihedral(crops[:, j]).astype(np.float32)
            p = np.asarray(model.predict_on_batch(xb), np.float64)
            total += p.reshape(8, BATCH, 30).sum(0)
        p = total / (8 * n_views)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
