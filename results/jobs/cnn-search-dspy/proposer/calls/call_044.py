"""Rung: a tighter central crop (42% of the frame instead of 50%) on the best measured recipe.

Base (a5a1072f4ece, rebuilt here from its description, starting from the f9fb1a8ae2cb file):
  * Backbone: ImageNet-pretrained ConvNeXtTiny (keras.applications) at 160 px.
    Head: pool -> LayerNorm -> dropout 0.2 -> 30 sigmoid outputs, with the bias set to the answer means.
  * Loader: the jpeg is decoded at FULL resolution, rotated by a random angle, a central crop
    is taken with a small shift and scale jitter, it is resized to 160 px, and random flips are applied.
  * Loss: masked MSE on the vote fractions of asked questions.
  * Optimiser: AdamW with layer-wise learning-rate decay. The head peak is 4e-4, multiplied by
    0.75 per ConvNeXt stage going down, and the stem gets 0.75^5. A wall-clock warm-up and cosine schedule drive it.
  * EMA of the trainable weights on the GPU, starting at half the run, with a window of about 10%
    of the steps. It is used for prediction.
  * Dense TTA: 4 PIL-rotated base angles (0, 22.5, 45, 67.5 degrees) x 8 dihedral views x crop
    scales 0.95 / 1.0 / 1.05, giving 96 views per galaxy, averaged.

The one step: CROP_FRAC 0.50 -> 0.42.
At 0.50, a 212 px region is shrunk to 160 px. At 0.42 the region is 178 px, so the network sees the
centre of the galaxy at almost the native SDSS pixel scale, at the same compute.
Going from the 83% crop to 50% was the clearest single gain measured so far.
The hardest questions (bulge shape, bulge size, spiral winding, arm count) are about the inner
structure of the galaxy, so this checks whether the trend continues.
The training loss sits at about the validation MSE, so the model is not overfitting. More detail
per pixel is a better bet than more regularisation.

Engineering detail (it does not change the images): before rotating, a sub-square just large
enough for the rotated crop is cut out, so the rotation touches fewer pixels.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "tighter 42% central crop (near native pixel scale at 160 px) instead of 50% on the best recipe: full-res ConvNeXtTiny, layer-wise LR decay, EMA, 96-view TTA"
CATEGORY = "data"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
HEAD_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.42        # side of the central crop as a fraction of the full frame (was 0.50)
SHIFT_FRAC = 0.03       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
EMA_START = 0.5         # fraction of the run after which the weight average starts
EMA_WINDOW = 0.10       # averaging window as a fraction of the expected number of steps
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)
WORKERS = 7
STOP_MARGIN = 80        # seconds kept for EMA swap, compiling the prediction step and returning


def _rgb(img):
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """Full-resolution PIL image -> (INPUT_PX, INPUT_PX, 3) uint8 crop around the centre."""
    from PIL import Image

    img = _rgb(img)
    s = min(img.size)
    c = s // 2
    side = CROP_FRAC * s * scale
    dx = dy = 0.0
    if train:
        angle = float(rng.uniform(0.0, 360.0))
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        dx = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        dy = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    half = side / 2.0
    # sub-square that still contains the crop after any rotation about the centre
    reach = (CROP_FRAC * s * 1.07 / 2.0 + SHIFT_FRAC * s) * 1.4143 + 2
    r = int(min(math.ceil(reach), c))
    sub = img.crop((c - r, c - r, c + r, c + r))
    if angle:
        sub = sub.rotate(float(angle), resample=Image.BILINEAR)
    box = (r + dx - half, r + dy - half, r + dx + half, r + dy + half)
    out = sub.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=box)
    x = np.asarray(out, dtype=np.uint8)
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


def layer_scales(model):
    """Variable path -> learning-rate multiplier (head 1, then x LAYER_DECAY per stage downwards)."""
    scales = {}
    for v in model.trainable_variables:
        path = str(getattr(v, "path", v.name))
        m_stage = re.search(r"stage_(\d+)", path)
        m_down = re.search(r"downsampling_block_(\d+)", path)
        if m_stage:
            depth = 4 - int(m_stage.group(1))
        elif m_down:
            depth = 4 - (int(m_down.group(1)) + 1)
        elif "stem" in path:
            depth = 5
        else:
            depth = 0
        scales[path] = float(LAYER_DECAY ** depth)
    return scales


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

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def __init__(self, scales, **kwargs):
            super().__init__(**kwargs)
            self._lr_scales = scales

        def update_step(self, gradient, variable, learning_rate):
            path = str(getattr(variable, "path", variable.name))
            s = self._lr_scales.get(path, 1.0)
            return super().update_step(gradient, variable, learning_rate * s)

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)
    scales = layer_scales(model)
    opt = LayerwiseAdamW(scales, learning_rate=HEAD_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=masked_mse)

    tv = list(model.trainable_variables)
    ema_update = jax.jit(lambda e, w, d: [a * d + b * (1.0 - d) for a, b in zip(e, w)],
                         donate_argnums=(0,))
    ema = None
    decay = 0.999
    steps = 0

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = HEAD_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        steps += 1
        ctx.step(len(x), float(logs["loss"]))
        if ema is None and frac >= EMA_START:
            est_total = steps / max(frac, 1e-3)
            window = max(20.0, EMA_WINDOW * est_total)
            decay = 1.0 - 1.0 / window
            ema = [jnp.array(v.value, copy=True) for v in tv]
        elif ema is not None:
            ema = ema_update(ema, [v.value for v in tv], decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    n_dihedral = 8 * BATCH
    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((n_dihedral, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        imgs = [_rgb(im) for im in images]
        n = len(imgs)
        total = np.zeros((BATCH, 30), np.float64)
        n_views = 0
        for angle in TTA_ANGLES:
            for sc in TTA_SCALES:
                x = np.stack([preprocess(im, False, angle=angle, scale=sc) for im in imgs]).astype(np.float32)
                if n < BATCH:  # one fixed shape, so the prediction step is compiled once
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30)
                total += p.sum(0)
                n_views += 8
        return np.clip(total / n_views, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
