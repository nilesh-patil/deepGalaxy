"""Rung: brightness and colour-balance jitter on the best ConvNeXtTiny recipe.

Starting point. The file of f9fb1a8ae2cb (ImageNet ConvNeXtTiny at 160 px, masked MSE with sigmoid
outputs, AdamW, wall-clock warm-up plus cosine). It is brought up to the best measured recipe
(a5a1072f4ece plus its dense test-time average) by the steps that were each measured on their own:
  * a tight central crop of 50% of the frame, decoded at FULL resolution and resized to 160 px
    (0.1768 -> 0.1751);
  * an exponential moving average of the weights, kept on the GPU from half the run with a window
    of about 10% of the steps, used at prediction (-> 0.1749). ConvNeXt has no batch norm, so
    only trainable weights are averaged;
  * layer-wise learning-rate decay: head at 4e-4, x0.75 per ConvNeXt stage going down, the stem
    lowest, through an AdamW subclass that scales the rate in update_step (-> 0.1745);
  * dense test-time averaging: 4 rendered base angles (0, 22.5, 45, 67.5 degrees) x 8 dihedral
    views x crop scales 0.95 / 1.0 / 1.05, 96 views per galaxy (best held-out value measured).

The ONE new step: during training only, every image gets a random overall brightness gain
(log-uniform, +-15%) and a small independent gain per colour channel (log-normal, sigma 5%),
applied to the uint8 crop in the loader processes and clipped to 0..255. SDSS images differ in
sky level, depth and colour stretch from field to field; the morphology answers do not depend on
that. The jitter asks the network to read shape rather than absolute brightness or colour
balance, which matters more the longer it trains (the final run is six times longer than a rung
and sees each galaxy about thirty times). It costs nothing in throughput: a few multiplications on
a 160 px array. Prediction uses the images as they are, with the same dense TTA as before.

Nothing else changes from the recipe above: same 160 px input, loader, loss, optimiser, schedule,
EMA and TTA.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "random brightness and per-channel colour gain jitter in training, on the best recipe (ConvNeXtTiny 160 px, tight 50% full-res crop, EMA, layer-wise LR decay, 96-view TTA)"
CATEGORY = "data"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4          # head; each ConvNeXt stage below gets LAYER_DECAY times the one above
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.5         # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.02       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
BRIGHT = 0.15           # overall gain exp(U(-BRIGHT, BRIGHT))
CHAN_SIGMA = 0.05       # per-channel gain exp(N(0, CHAN_SIGMA))
EMA_START = 0.5         # fraction of the run after which the weight average starts
EMA_WINDOW = 0.10       # window of the average as a fraction of all steps
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)
WORKERS = 7
STOP_MARGIN = 80        # seconds kept for the EMA swap, compiling the prediction step and returning


def render(img, angle, scale, dx, dy):
    """Full-resolution PIL image -> (INPUT_PX, INPUT_PX, 3) uint8 crop, rotated by ``angle`` degrees."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    w = img.size[0]
    side = CROP_FRAC * w * scale
    cx = w / 2.0 + dx * w
    cy = w / 2.0 + dy * w
    if angle % 360.0 != 0.0:
        m = 0.75 * side  # half of a 1.5 x side square: covers the rotated crop (needs 0.707)
        box = (int(math.floor(cx - m)), int(math.floor(cy - m)),
               int(math.ceil(cx + m)), int(math.ceil(cy + m)))
        sub = img.crop(box)
        sub = sub.rotate(float(angle), resample=Image.BILINEAR)
        ccx = (box[2] - box[0]) / 2.0
        ccy = (box[3] - box[1]) / 2.0
        half = side / 2.0
        out = sub.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                         box=(ccx - half, ccy - half, ccx + half, ccy + half))
    else:
        half = side / 2.0
        out = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                         box=(cx - half, cy - half, cx + half, cy + half))
    return np.asarray(out, dtype=np.uint8)


def preprocess_train(img, rng):
    x = render(img, float(rng.uniform(0.0, 360.0)),
               1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER)),
               float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)),
               float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)))
    if rng.integers(0, 2):
        x = x[:, ::-1]
    if rng.integers(0, 2):
        x = x[::-1]
    # the new step: brightness and colour-balance jitter
    gain = math.exp(float(rng.uniform(-BRIGHT, BRIGHT))) * np.exp(rng.normal(0.0, CHAN_SIGMA, 3))
    x = np.clip(x.astype(np.float32) * gain.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(x)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess_train(_SPLIT.image(int(i)), rng) for i in rows])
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


def lr_depth(path):
    """How many ConvNeXt stages below the head a variable sits (0 for the head)."""
    m = re.search(r"stage_(\d)", path)
    if m:
        return 4 - int(m.group(1))           # stage 3 -> 1, stage 0 -> 4
    m = re.search(r"downsampling_block_(\d)", path)
    if m:
        return 3 - int(m.group(1))           # block i feeds stage i+1
    if "stem" in path:
        return 5
    return 0


def make_optimizer():
    import keras

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            path = getattr(variable, "path", None) or variable.name
            s = LAYER_DECAY ** lr_depth(path)
            if s != 1.0:
                learning_rate = learning_rate * s
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerwiseAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    return opt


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
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)
    opt = make_optimizer()
    model.compile(optimizer=opt, loss=masked_mse)

    tv = model.trainable_variables
    depths = [lr_depth(getattr(v, "path", None) or v.name) for v in tv]
    print("layer-wise LR: variables per depth", {d: depths.count(d) for d in sorted(set(depths))})

    @jax.jit
    def ema_update(ema, ws, d):
        return [e * d + w.astype(e.dtype) * (1.0 - d) for e, w in zip(ema, ws)]

    ema = None
    ema_decay = None
    steps = 0
    t_first = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        loss = float(logs["loss"])
        ctx.step(len(x), loss)
        steps += 1
        if t_first is None:
            t_first = time.time()
            steps_at_first = steps

        if frac >= EMA_START:
            ws = [v.value for v in tv]
            if ema is None:
                elapsed = max(time.time() - t_first, 1.0)
                rate = max(steps - steps_at_first, 1) / elapsed
                total = steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
                window = max(EMA_WINDOW * total, 20.0)
                ema_decay = np.float32(1.0 - 1.0 / window)
                ema = [jax.numpy.array(w, dtype="float32") for w in ws]
                print(f"EMA starts at step {steps}, window {window:.0f} steps")
            else:
                ema = ema_update(ema, ws, ema_decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    n_views = 8 * BATCH
    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((n_views, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        imgs = [im if im.mode == "RGB" else im.convert("RGB") for im in images]
        n = len(imgs)
        total = np.zeros((BATCH, 30), np.float64)
        count = 0
        for angle in TTA_ANGLES:
            for scale in TTA_SCALES:
                x = np.stack([render(im, angle, scale, 0.0, 0.0) for im in imgs]).astype(np.float32)
                if n < BATCH:  # one fixed shape, so the prediction step is compiled once
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
                total += p.reshape(8, BATCH, 30).mean(0)
                count += 1
        return np.clip(total / count, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
