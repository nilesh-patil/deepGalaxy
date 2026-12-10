"""Best recipe (rung a5a1072f4ece, rebuilt from its description, with the 96-view dense TTA that the
held-out runs used) with ONE change: the training loss.

The base, rebuilt from its description:
* keras.applications ConvNeXtTiny with ImageNet weights at 160 px, include_preprocessing=True,
  so the input is 0..255 float. Head: LayerNormalization (float32) -> Dropout 0.2 -> Dense(30,
  sigmoid, float32). mixed_float16.
* Loader: 7 spawn workers. Each image is decoded at full resolution (no draft). A tight central
  50% crop with scale jitter of +-6% and a centre shift of +-2.5% of the frame. A sub-square just
  large enough for the rotation is cut out first, rotated by a uniform 0-360 degree angle, then
  the crop box is resized to 160 px. Random h/v flips. Returns uint8.
* AdamW with weight decay 0.05 (no decay on bias/gamma/beta/layer_scale) and layer-wise LR decay
  of 0.75 per ConvNeXt stage. The head gets 1. Stage s gets 0.75^(4-s). Downsampling block d gets
  0.75^(4-(d+1)). The stem gets 0.75^5. Peak 4e-4 with a 3% warm-up and a cosine decay over the
  time actually available, computed from ctx.time_left().
* EMA of the trainable weights from half the run. Its window is 10% of the estimated total steps,
  and batch-norm-like statistics are never averaged. The EMA weights are used for prediction.
* Prediction uses 4 rotation angles (0/22.5/45/67.5) x 3 crop scales (0.95/1.0/1.05) x 8 dihedral
  views, which gives 96 views, averaged. Batches are padded to 64, so each call is one compiled
  shape of 512 images.

The one change (literature step, arXiv:2102.08414): the network's 30 sigmoid outputs become
Dirichlet concentrations alpha = 1 + 99 * sigmoid. The loss is the negative log-likelihood of the
vote COUNTS k = round(fraction * votes of the question), with N = sum k per question:
    -[lgamma(A) - lgamma(N+A) + sum_i (lgamma(k_i+alpha_i) - lgamma(alpha_i))],  A = sum alpha_i
summed over the 10 questions and averaged over the batch. The count-only constant is dropped.
An unasked question has N = 0, so its terms cancel exactly. It adds nothing to the loss or the
gradient, which masks it without an explicit mask. Questions with few votes weigh less.
The predicted fraction is alpha_i / A per question. The per-question sums are explicit slices
rather than a matrix product, so the cancellation is not spoiled by reduced-precision matmuls.
The head bias starts so that alpha is about 30 x the mean training fraction.

Earlier results to compare with: on EfficientNetV2B0 this loss tied masked MSE (0.1799 both).
A plain multinomial with per-question softmax on ConvNeXtTiny gave 0.1756 against 0.1751.
This rung measures the Dirichlet version on the full best recipe, including dense TTA.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np
from PIL import Image

IDEA = "best ConvNeXtTiny recipe (160 px tight full-res crop, layer decay, EMA, 96-view TTA) with a Dirichlet-multinomial loss on vote counts instead of masked MSE"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny"
INPUT_PX = 160
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add nothing)"

PX = 160
CROP_FRAC = 0.50
BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
STOP_MARGIN = 80
WORKERS = 7
AHEAD = 32
EMA_START = 0.5
EMA_WINDOW_FRAC = 0.10
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)
ALPHA_SPAN = 99.0  # alpha = 1 + ALPHA_SPAN * sigmoid, i.e. 1..100

_BILINEAR = Image.Resampling.BILINEAR


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """Tight full-resolution crop, rotated, resized to PX; uint8 (PX, PX, 3)."""
    img = img.convert("RGB")
    w, h = img.size
    side = CROP_FRAC * min(w, h) * scale
    cx, cy = w / 2.0, h / 2.0
    if train:
        side *= rng.uniform(0.94, 1.06)
        cx += rng.uniform(-0.025, 0.025) * w
        cy += rng.uniform(-0.025, 0.025) * h
        angle = rng.uniform(0.0, 360.0)
    half = side / 2.0
    r = int(math.ceil(half * 1.4143 + 2))
    icx, icy = int(round(cx)), int(round(cy))
    sub = img.crop((icx - r, icy - r, icx + r, icy + r))
    if angle:
        sub = sub.rotate(angle, resample=_BILINEAR)
    box = (r - half, r - half, r + half, r + half)
    out = sub.resize((PX, PX), _BILINEAR, box=box)
    x = np.asarray(out, dtype=np.uint8)
    if train:
        if rng.random() < 0.5:
            x = x[:, ::-1]
        if rng.random() < 0.5:
            x = x[::-1]
    return np.ascontiguousarray(x)


# --- loader processes ---
_SPLIT = None
_QIDX = None


def _init_worker(split, qidx):
    global _SPLIT, _QIDX
    _SPLIT = split
    _QIDX = qidx


def vote_counts(targets, votes, qidx):
    """Votes per answer = round(fraction * votes of its question); 0 where the question was not asked."""
    v = np.asarray(votes, np.float64)[:, qidx]
    t = np.asarray(targets, np.float64)
    ok = np.isfinite(t)
    return np.where(ok, np.rint(np.where(ok, t, 0.0) * v), 0.0).astype(np.float32)


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    k = vote_counts(_SPLIT.targets[rows], _SPLIT.votes[rows], _QIDX)
    return x, k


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


def make_dm_loss(slices):
    def dm_loss(y_true, y_pred):
        import jax.numpy as jnp
        from jax.scipy.special import gammaln

        k = jnp.asarray(y_true, jnp.float32)
        alpha = 1.0 + ALPHA_SPAN * jnp.asarray(y_pred, jnp.float32)
        ll = jnp.sum(gammaln(k + alpha) - gammaln(alpha), axis=-1)
        for a, b in slices:
            big_a = jnp.sum(alpha[:, a:b], axis=-1)
            n = jnp.sum(k[:, a:b], axis=-1)
            ll = ll + gammaln(big_a) - gammaln(n + big_a)
        return -jnp.mean(ll)

    return dm_loss


def to_fractions(p, slices):
    """Sigmoid outputs -> alpha -> per-question fractions alpha_i / A."""
    alpha = 1.0 + ALPHA_SPAN * np.asarray(p, np.float64)
    out = np.empty_like(alpha)
    for a, b in slices:
        out[..., a:b] = alpha[..., a:b] / alpha[..., a:b].sum(-1, keepdims=True)
    return out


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


def train(ctx):
    import keras
    import jax
    import jax.numpy as jnp

    keras.utils.set_random_seed(0)

    # question structure
    slices, qidx, pos = [], [], 0
    for qi, (q, answers) in enumerate(ctx.questions.items()):
        n = len(answers)
        slices.append((pos, pos + n))
        qidx.extend([qi] * n)
        pos += n
    qidx = np.asarray(qidx, np.int64)

    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(
        WORKERS, initializer=_init_worker, initargs=(split, qidx))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_float16")
    base = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(PX, PX, 3),
        pooling="avg", include_preprocessing=True)
    means = np.asarray(ctx.answer_means, np.float64)
    alpha0 = np.clip(30.0 * means, 1.02, 95.0)
    p0 = np.clip((alpha0 - 1.0) / ALPHA_SPAN, 1e-3, 1 - 1e-3)
    b0 = np.log(p0 / (1 - p0)).astype(np.float32)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(base.output)
    x = keras.layers.Dropout(0.2, name="head_dropout")(x)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32", name="head_dense",
                             bias_initializer=keras.initializers.Constant(b0))(x)
    model = keras.Model(base.input, out)

    factors = {}
    for v in model.trainable_variables:
        f = lr_factor(v.path)
        if f != 1.0:
            factors[v.path] = f

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = factors.get(variable.path, 1.0)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=make_dm_loss(slices))

    from functools import partial

    @partial(jax.jit, donate_argnums=(0,))
    def ema_update(ema, w, d):
        return [e * d + x_ * (1.0 - d) for e, x_ in zip(ema, w)]

    tvars = model.trainable_variables
    ema = None
    decay = None
    steps = 0
    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)

    while True:
        left = ctx.time_left()
        if left <= STOP_MARGIN:
            break
        frac = min(max(1.0 - (left - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = lr
        xb, yb = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(xb.astype(np.float32), yb, return_dict=True)
        steps += 1
        ctx.step(len(xb), float(logs["loss"]))
        if ema is None and frac >= EMA_START:
            total_est = steps / max(frac, 1e-3)
            window = max(20.0, EMA_WINDOW_FRAC * total_est)
            decay = jnp.asarray(1.0 - 1.0 / window, jnp.float32)
            ema = [jnp.array(v.value, copy=True) for v in tvars]
        elif ema is not None:
            ema = ema_update(ema, [v.value for v in tvars], decay)

    pool.terminate()
    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    n_views = 8 * BATCH
    model.predict_on_batch(np.zeros((n_views, PX, PX, 3), np.float32))

    def dihedral(x):
        views = []
        for k in range(4):
            r = np.rot90(x, k, axes=(1, 2))
            views.append(r)
            views.append(r[:, :, ::-1])
        return np.ascontiguousarray(np.concatenate(views))

    def predict(images):
        n = len(images)
        acc = np.zeros((n, 30), np.float64)
        count = 0
        for ang in TTA_ANGLES:
            for sc in TTA_SCALES:
                x = np.stack([preprocess(im, False, angle=ang, scale=sc) for im in images]).astype(np.float32)
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                p = np.asarray(model.predict_on_batch(dihedral(x)), np.float64).reshape(8, BATCH, 30)
                acc += to_fractions(p, slices).sum(0)[:n]
                count += 8
        return np.clip(acc / count, 0.0, 1.0)

    return {"predict": predict, "model": model}
