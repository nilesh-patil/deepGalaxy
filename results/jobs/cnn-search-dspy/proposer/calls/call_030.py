"""Rung: stochastic depth on the best ConvNeXtTiny recipe.

ONE named step from the best measured recipe (ConvNeXtTiny, ImageNet weights, 160 px, tight central
50% crop decoded at full resolution, masked MSE with sigmoid outputs, AdamW with layer-wise learning
rate decay, EMA of the weights from half the run, and the dense test-time augmentation that scored best
on held-out data). The added step is stochastic depth (drop path): the residual branch of each of
the 18 ConvNeXt blocks is dropped for a whole sample at random during training. The rate rises
linearly from 0 at the first block to 0.1 at the last, which is the value the ConvNeXt paper uses
for the Tiny model. The 2025 baselines of this collection's paper also train with stochastic depth.
At prediction time every block is kept, so the TTA and EMA work as before.

How the drop path is inserted. keras.applications.ConvNeXtTiny builds each block as
``inputs + layer(branch)``. With drop_path_rate 0, ``layer`` is a linear Activation named
``..._identity``. The pretrained model is built as usual. Then keras.models.clone_model rebuilds the
graph and REUSES every layer object, so all ImageNet weights stay shared. Each identity is replaced by
``Dropout(rate, noise_shape=(None, 1, 1, 1))``. Dropout with that noise shape is exactly per-sample
stochastic depth: the branch is zeroed for a sample, and otherwise scaled by 1/(1 - rate). Its random
draws come from Dropout's own seed generator, so they are safe under JAX tracing.

The rest is a reconstruction of the best recipe, file 467285e2dfe6 being the starting point:
* Loader: 7 spawn processes. Each full-resolution decode crops a patch around the centre (with
  random shift and scale jitter), rotates it by a random angle from 0 to 360 degrees in PIL, and
  resizes the central 50% box (212 px of the 424 px frame) to 160 px. It then applies a random flip
  and sends uint8.
* Model: ConvNeXtTiny (include_preprocessing, 0..255 input), global average pool, LayerNorm (as in
  the ImageNet head), dropout 0.2, and 30 sigmoid outputs in float32. Their biases start at the
  log-odds of the training mean.
* Optimiser: AdamW with weight decay 0.05 and mixed_float16. The peak LR is 4e-4 at the head and
  x0.75 per ConvNeXt stage going down (the stem gets 0.75^5). The scaling sits in update_step of an
  AdamW subclass. Warm-up runs for 3%, then a cosine decays to zero, all on the wall clock.
* EMA of the trainable weights runs on the GPU from half the run. Its window is 10% of the expected
  number of steps, estimated from the measured step rate. There are no batch-norm statistics in
  ConvNeXt, so nothing else is averaged.
* Prediction uses the EMA weights. There are 4 PIL-rotated base angles (0, 22.5, 45, 67.5 degrees),
  each with the 8 flips / quarter turns, and 3 crop scales (0.95, 1.0, 1.05): 96 views. They are run
  in 12 calls of one compiled shape (8 x 64 images).
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "stochastic depth (drop path rising to 0.1 over the 18 blocks) added to the best ConvNeXtTiny recipe (160 px tight full-res crop, layer-wise LR decay, weight EMA, 96-view TTA)"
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
DROP_PATH = 0.1         # stochastic depth rate of the last block (linear from 0 at the first)
CROP_FRAC = 0.5         # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.03       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
WORKERS = 7
STOP_MARGIN = 75        # seconds kept for the EMA swap, compiling the prediction step and returning
EMA_START = 0.5         # fraction of the run after which the weight average starts
EMA_WINDOW_FRAC = 0.10  # EMA window as a fraction of the expected number of steps
EMA_MIN_WINDOW = 20.0
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)
SQRT2 = math.sqrt(2.0)


def preprocess(img, angle=0.0, scale=1.0, dx=0.0, dy=0.0, flip_h=False, flip_v=False):
    """PIL image -> (INPUT_PX, INPUT_PX, 3) uint8: rotated, tight central crop resized to INPUT_PX."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    side = CROP_FRAC * min(w, h) * scale
    half = side / 2.0
    cx = w / 2.0 + dx * w
    cy = h / 2.0 + dy * h
    if angle % 360.0 != 0.0:
        r = half * SQRT2 + 3.0
        x0, y0 = int(math.floor(cx - r)), int(math.floor(cy - r))
        x1, y1 = int(math.ceil(cx + r)), int(math.ceil(cy + r))
        patch = img.crop((x0, y0, x1, y1))
        cx -= x0
        cy -= y0
        patch = patch.rotate(float(angle), resample=Image.BILINEAR, center=(cx, cy))
    else:
        patch = img
    out = patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                       box=(cx - half, cy - half, cx + half, cy + half))
    x = np.asarray(out, dtype=np.uint8)
    if flip_h:
        x = x[:, ::-1]
    if flip_v:
        x = x[::-1]
    return np.ascontiguousarray(x)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    xs = []
    for i in rows:
        xs.append(preprocess(
            _SPLIT.image(int(i)),
            angle=float(rng.uniform(0.0, 360.0)),
            scale=1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER)),
            dx=float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)),
            dy=float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)),
            flip_h=bool(rng.integers(0, 2)),
            flip_v=False))
    return np.stack(xs), _SPLIT.targets[rows]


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


def _is_block_identity(keras, layer):
    if not isinstance(layer, keras.layers.Activation) or "block" not in layer.name:
        return False
    try:
        act = str(layer.get_config().get("activation", ""))
    except Exception:
        act = ""
    return "linear" in act or layer.name.endswith("_identity")


def build_model(answer_means):
    """ConvNeXtTiny (ImageNet) with drop path in every block, plus the 30-answer head.

    Returns the model and a dict id(variable) -> learning-rate factor (layer-wise decay)."""
    import keras

    base = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)

    identities = [l for l in base.layers if _is_block_identity(keras, l)]
    if not identities:
        raise RuntimeError("no residual identity layers found in ConvNeXtTiny; cannot add drop path")
    n = len(identities)
    rates = {l.name: DROP_PATH * i / max(n - 1, 1) for i, l in enumerate(identities)}
    swapped = []

    def swap(layer):
        rate = rates.get(getattr(layer, "name", None), 0.0)
        if rate > 0.0 and _is_block_identity(keras, layer):
            swapped.append(layer.name)
            return keras.layers.Dropout(rate, noise_shape=(None, 1, 1, 1),
                                        name=layer.name.replace("_identity", "") + "_drop_path")
        return layer  # reuse the layer object itself: the ImageNet weights stay shared

    backbone = keras.models.clone_model(base, clone_function=swap)
    if len(swapped) != sum(1 for r in rates.values() if r > 0.0):
        raise RuntimeError(f"drop path inserted in {len(swapped)} of {n} blocks")
    print(f"drop path in {len(swapped)} of {n} ConvNeXt blocks, max rate {DROP_PATH}", flush=True)

    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    model = keras.Model(inp, out, name="convnext_tiny_droppath_answers")

    # layer-wise learning-rate factors: head 1, stage 3 x0.75, ..., stage 0 x0.75^4, stem x0.75^5
    scales = {}
    counted = 0
    for layer in backbone.layers:
        name = layer.name
        m = re.search(r"_stage_(\d+)_", name)
        if m:
            s = int(m.group(1))
        else:
            m = re.search(r"downsampling_block_(\d+)", name)
            if m:
                s = int(m.group(1)) + 1
            elif "stem" in name:
                s = -1
            else:
                continue
        f = LAYER_DECAY ** (4 - s)
        for v in layer.trainable_weights:
            scales[id(v)] = f
            counted += 1
    print(f"layer-wise LR factors set on {counted} variables", flush=True)
    return model, scales


def make_optimizer(keras, scales):
    class LayerwiseAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = scales.get(id(variable), 1.0)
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
    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model, scales = build_model(ctx.answer_means)
    opt = make_optimizer(keras, scales)
    model.compile(optimizer=opt, loss=masked_mse)

    ema_step = jax.jit(lambda e, p, d: [ei * d + pi.astype(ei.dtype) * (1.0 - d) for ei, pi in zip(e, p)],
                       donate_argnums=(0,))

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    steps = 0
    t_first_left = None
    tvars = None
    ema = None
    decay = None
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
        steps += 1
        if steps == 1:
            t_first_left = ctx.time_left()
            tvars = list(model.trainable_variables)
            continue
        if ema is None:
            if frac >= EMA_START:
                elapsed = max(t_first_left - ctx.time_left(), 1e-3)
                rate = (steps - 1) / elapsed
                remaining = rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
                window = max(EMA_MIN_WINDOW, EMA_WINDOW_FRAC * (steps + remaining))
                decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
                ema = [jnp.array(v.value, copy=True) for v in tvars]
                print(f"EMA from step {steps}, window {window:.0f} steps", flush=True)
        else:
            ema = ema_step(ema, [v.value for v in tvars], decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        n = len(images)
        total = np.zeros((BATCH, 30), np.float64)
        n_views = 0
        for angle in TTA_ANGLES:
            for sc in TTA_SCALES:
                x = np.stack([preprocess(im, angle=angle, scale=sc) for im in images]).astype(np.float32)
                if n < BATCH:  # one fixed shape, so the prediction step is compiled once
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30)
                total += p.mean(0)
                n_views += 1
        return np.clip(total / n_views, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
