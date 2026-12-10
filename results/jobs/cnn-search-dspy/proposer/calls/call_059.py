"""Best recipe with the Dirichlet-multinomial vote-count loss (one step: the training loss).

Base: rung a5a1072f4ece, rebuilt from its description (no file was shown), together with the
parts the BEST RECIPE lists on top of it: head LayerNorm and the 96-view dense test-time
augmentation. Everything except the loss is kept as described:
* keras.applications ConvNeXtTiny, ImageNet weights, 160 px input, include_preprocessing=True
  (0..255 float input), global average pooling, mixed_float16.
* Head: LayerNormalization(1e-6, float32) -> Dropout(0.2) -> Dense(30, float32).
* Loader: 7 spawn workers, batches of 64, 32 batches prefetched. Full-resolution decode (no
  draft), central crop of 50% of the frame, scale jitter +-6%, centre shift +-2.5%. A sub-square
  just large enough is cut, rotated by a uniform 0-360 degree angle (bilinear), the crop box is
  resized to 160 px (bilinear), random h/v flips, uint8.
* AdamW, weight decay 0.05 (not on bias/gamma/beta/layer_scale), layer-wise LR decay: head 1,
  stage s 0.75^(4-s), downsampling block d 0.75^(4-(d+1)), stem 0.75^5. Peak LR 4e-4, linear
  warm-up over 3% of the run, cosine to zero, all in terms of ctx.time_left().
* EMA of the trainable weights (never of any statistics) from half of the run, window 10% of
  the estimated total steps, on the GPU with a donated jitted update; used for prediction.
* Prediction: 4 rotation angles (0, 22.5, 45, 67.5) x 3 crop scales (0.95, 1.0, 1.05) x the
  8 dihedral views = 96 views, averaged, one compiled shape (512 images).

The one step: the loss. Following arXiv:2102.08414, each output is a Dirichlet concentration
alpha = 1 + 99 * sigmoid(z), and per question the loss is the negative log-likelihood of the
vote COUNTS k (k = round(fraction * votes of the question), 0 where unasked) under a
Dirichlet-multinomial:
    -[lgamma(A) - lgamma(N + A) + sum_i (lgamma(k_i + alpha_i) - lgamma(alpha_i))],
A = sum alpha over the question's answers, N = sum k. Terms depending only on k are constants
and dropped. An unasked question (N = 0) contributes exactly zero, questions with few votes
weigh less. The predicted fraction is alpha_i / A, so every question's fractions sum to one.
On EfficientNetV2B0 this loss tied MSE (0.1799 both); this rung measures it on the best
backbone and recipe. The output bias starts at concentrations proportional to the mean
training fractions. TTA averages fractions (not concentrations).
"""

import math
import multiprocessing
import os
import re
import time
from collections import deque

import numpy as np
from PIL import Image

IDEA = "best recipe (ConvNeXtTiny 160 px, tight full-res crop, LLRD, EMA, 96-view TTA) with a Dirichlet-multinomial loss on vote counts instead of masked MSE"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny imagenet"
INPUT_PX = 160
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add nothing)"

BATCH = 64
PX = 160
CROP_FRAC = 0.50
SCALE_JIT = 0.06
SHIFT_JIT = 0.025
WORKERS = 7
AHEAD = 32

PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
EMA_START = 0.5
EMA_WINDOW_FRAC = 0.10
STOP_MARGIN = 80.0

ALPHA_MIN = 1.0
ALPHA_MAX = 100.0

TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)
N_VIEWS = len(TTA_ANGLES) * len(TTA_SCALES) * 8

BILINEAR = Image.Resampling.BILINEAR


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """Tight central crop at full resolution, rotated, resized to PX; uint8 (PX, PX, 3)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    side = CROP_FRAC * min(w, h)
    cx, cy = w / 2.0, h / 2.0
    if train:
        side *= 1.0 + rng.uniform(-SCALE_JIT, SCALE_JIT)
        cx += rng.uniform(-SHIFT_JIT, SHIFT_JIT) * w
        cy += rng.uniform(-SHIFT_JIT, SHIFT_JIT) * h
        angle = float(rng.uniform(0.0, 360.0))
    else:
        side *= scale
    half = side / 2.0 * 1.415 + 2.0
    x0 = int(math.floor(cx - half))
    y0 = int(math.floor(cy - half))
    x1 = int(math.ceil(cx + half))
    y1 = int(math.ceil(cy + half))
    sub = img.crop((x0, y0, x1, y1))
    scx, scy = cx - x0, cy - y0
    if angle:
        sub = sub.rotate(angle, resample=BILINEAR, center=(scx, scy))
    out = sub.resize((PX, PX), BILINEAR,
                     box=(scx - side / 2.0, scy - side / 2.0, scx + side / 2.0, scy + side / 2.0))
    x = np.asarray(out, dtype=np.uint8)
    if train:
        if rng.random() < 0.5:
            x = x[:, ::-1]
        if rng.random() < 0.5:
            x = x[::-1]
    return np.ascontiguousarray(x)


def vote_counts(targets, votes, qidx):
    """Votes per answer: round(fraction * votes of its question); 0 where the question was not asked."""
    n = votes[:, qidx].astype(np.float32)
    finite = np.isfinite(targets)
    k = np.round(np.where(finite, targets, 0.0) * n)
    return np.where(finite, k, 0.0).astype(np.float32)


# --- loader processes ---
_SPLIT = None
_QIDX = None


def _init_worker(split, qidx):
    global _SPLIT, _QIDX
    _SPLIT = split
    _QIDX = qidx


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    y = vote_counts(np.asarray(_SPLIT.targets[rows]), np.asarray(_SPLIT.votes[rows]), _QIDX)
    return x, y


def batches(pool, n_rows, ahead=AHEAD):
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


def lr_factor(path):
    m = re.search(r"downsampling_block_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - (int(m.group(1)) + 1))
    m = re.search(r"stage_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - int(m.group(1)))
    if "stem" in path:
        return LAYER_DECAY ** 5
    return 1.0


def dihedral(x):
    """8 dihedral views of a (B, H, W, C) batch, stacked view-major."""
    views = []
    for flip in (False, True):
        base = x[:, :, ::-1] if flip else x
        for k in range(4):
            views.append(np.rot90(base, k, axes=(1, 2)))
    return np.ascontiguousarray(np.concatenate(views, 0))


def train(ctx):
    split = ctx.train_split()
    qidx = []
    for qi, (_q, answers) in enumerate(ctx.questions.items()):
        qidx.extend([qi] * len(answers))
    qidx = np.asarray(qidx, dtype=np.int64)
    assert len(qidx) == 30
    n_q = int(qidx.max()) + 1

    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, qidx))
    feed = batches(pool, len(split))

    import jax
    import jax.numpy as jnp
    import keras
    from jax.scipy.special import gammaln

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")

    M = np.zeros((30, n_q), np.float32)
    M[np.arange(30), qidx] = 1.0
    Mj = jnp.asarray(M)

    def dm_nll(y_true, y_pred):
        k = jnp.asarray(y_true, jnp.float32)
        alpha = jnp.asarray(y_pred, jnp.float32)
        A = alpha @ Mj
        N = k @ Mj
        per_q = gammaln(A) - gammaln(N + A)
        per_a = gammaln(k + alpha) - gammaln(alpha)
        return -(jnp.sum(per_q, axis=-1) + jnp.sum(per_a, axis=-1))

    class Concentration(keras.layers.Layer):
        def call(self, z):
            return ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) * keras.ops.sigmoid(z)

    base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet", input_shape=(PX, PX, 3),
                                           pooling="avg", include_preprocessing=True)
    inp = keras.Input((PX, PX, 3), name="image")
    f = base(inp)
    f = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_ln")(f)
    f = keras.layers.Dropout(0.2, name="head_dropout")(f)
    z = keras.layers.Dense(30, dtype="float32", name="head_dense")(f)
    alpha_out = Concentration(dtype="float32", name="head_alpha")(z)
    model = keras.Model(inp, alpha_out)

    # initial concentrations proportional to the mean training fractions of each question
    means = np.clip(np.asarray(ctx.answer_means, np.float64), 1e-3, 1.0)
    alpha0 = np.zeros(30)
    for q in range(n_q):
        idx = np.where(qidx == q)[0]
        m = means[idx] / means[idx].sum()
        c = min(max(5.0, 1.05 / m.min()), 0.95 * ALPHA_MAX / m.max())
        alpha0[idx] = np.clip(c * m, 1.05, 0.95 * ALPHA_MAX)
    s0 = (alpha0 - ALPHA_MIN) / (ALPHA_MAX - ALPHA_MIN)
    model.get_layer("head_dense").bias.assign(np.log(s0 / (1.0 - s0)).astype(np.float32))

    factors = {v.path: lr_factor(v.path) for v in model.trainable_variables}
    counts = {}
    for fct in factors.values():
        counts[round(fct, 4)] = counts.get(round(fct, 4), 0) + 1
    print("layer-wise LR factors (factor: n variables):", sorted(counts.items()), flush=True)

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def __init__(self, lr_factors, **kw):
            super().__init__(**kw)
            self._lr_factors = dict(lr_factors)

        def update_step(self, gradient, variable, learning_rate):
            fct = self._lr_factors.get(variable.path, 1.0)
            if fct != 1.0:
                learning_rate = learning_rate * fct
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(factors, learning_rate=PEAK_LR * 0.002, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception as e:  # noqa: BLE001
        print("exclude_from_weight_decay failed:", e, flush=True)
    model.compile(optimizer=opt, loss=dm_nll, jit_compile=True)

    @jax.jit
    def _ema_update_impl(e, w, d):
        return tuple(ei * d + wi.astype(ei.dtype) * (1.0 - d) for ei, wi in zip(e, w))

    ema_update = jax.jit(_ema_update_impl, donate_argnums=(0,))

    tv = model.trainable_variables

    # first step (includes compilation) at a tiny learning rate
    x, y = next(feed)
    model.reset_metrics()
    logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
    ctx.step(len(x), float(logs["loss"]))
    t_first = time.time()
    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    steps = 1
    steps_after_first = 0
    ema = None
    ema_decay = None

    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        warm = min(1.0, max(frac, 0.002) / WARMUP_FRAC)
        opt.learning_rate = PEAK_LR * warm * 0.5 * (1.0 + math.cos(math.pi * frac))

        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
        steps += 1
        steps_after_first += 1

        if ema is None and frac >= EMA_START:
            elapsed = max(time.time() - t_first, 1e-3)
            rate = steps_after_first / elapsed
            total_est = steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
            window = max(20.0, EMA_WINDOW_FRAC * total_est)
            ema_decay = jnp.float32(1.0 - 1.0 / window)
            ema = tuple(jnp.array(v.value, copy=True) for v in tv)
            print(f"EMA start at step {steps}, est. total {total_est:.0f}, window {window:.0f}", flush=True)
        elif ema is not None:
            ema = ema_update(ema, tuple(v.value for v in tv), ema_decay)

    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    def to_fractions(alpha):
        A = alpha @ M
        return alpha / (A @ M.T)

    model.predict_on_batch(np.zeros((8 * BATCH, PX, PX, 3), np.float32))

    def predict(images):
        n = len(images)
        imgs = [im.convert("RGB") for im in images]
        total = np.zeros((BATCH, 30), np.float64)
        for ang in TTA_ANGLES:
            for sc in TTA_SCALES:
                x = np.stack([preprocess(im, False, angle=ang, scale=sc) for im in imgs])
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.uint8)])
                views = dihedral(x).astype(np.float32)
                alpha = np.asarray(model.predict_on_batch(views), np.float64).reshape(8, BATCH, 30)
                total += to_fractions(alpha).sum(0)
        return np.clip(total / N_VIEWS, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
