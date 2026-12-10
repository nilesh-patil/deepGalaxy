"""Loss rung: the best ConvNeXtTiny recipe with the Dirichlet-multinomial vote-count loss of arXiv:2102.08414.

Base: candidate a5a1072f4ece (ImageNet ConvNeXtTiny at 160 px, tight full-resolution crop, layer-wise
LR decay, EMA of the weights), rebuilt from its description, together with the parts the BEST RECIPE
adds on top of it: head LayerNorm, the 42% crop with rotation applied to a sub-square cut just large
enough, and the 96-view dense TTA (4 base angles x 3 crop scales x 8 dihedral views).

The ONE step: the training loss. Instead of masked MSE on sigmoid fractions, the head gives one
Dirichlet concentration per answer, alpha = 1 + 99 * sigmoid(z) (squashed to 1..100 as in the paper),
and the loss is the negative log-likelihood of the vote COUNTS k of each question (N = sum of k):
    log p(k | alpha, N) = lgamma(N+1) - sum lgamma(k_i+1) + lgamma(A) - lgamma(N+A)
                          + sum [lgamma(k_i+alpha_i) - lgamma(alpha_i)],   A = sum alpha_i
summed over the 10 questions, averaged over the batch. Counts are round(fraction * votes of the
question), with 0 for unasked questions; an unasked question has N = 0, so it contributes exactly zero
to the loss and the gradient, and questions with few votes weigh less. The predicted fraction is
alpha_i / A of its question; the TTA averages these fractions over the 96 views.

Earlier evidence: on EfficientNetV2B0 this loss tied MSE (0.1799 both); the multinomial loss with a
per-question softmax on ConvNeXtTiny gave 0.1756. This rung measures the paper's loss itself on the
best backbone and pipeline, where it may help most because it weights questions by their vote counts
and so trusts the hard, sparsely answered questions less.

Everything else as in the recipe: mixed_float16 (head LayerNorm and output Dense in float32), AdamW
with weight decay 0.05 (not on bias/gamma/beta/layer scale), peak LR 4e-4 for the head and x0.75 per
ConvNeXt stage down to the stem (0.75^5), warm-up over the first 3% and cosine decay on the wall clock,
EMA of the trainable weights from half the run with a window of 10% of the estimated steps, 7 spawn
loader processes decoding at full resolution.
"""

import math
import multiprocessing
import os
import re
import time
from collections import deque

import numpy as np
from PIL import Image

IDEA = "best ConvNeXtTiny recipe (42% full-res crop, layer-wise LR decay, EMA, 96-view TTA) with the Dirichlet-multinomial loss on vote counts instead of masked MSE"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny imagenet"
INPUT_PX = 160
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts per question (concentrations 1..100), summed over questions; unasked questions add nothing"

BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
STOP_MARGIN = 80.0
EMA_START = 0.5
EMA_WINDOW = 0.10
CROP_FRAC = 0.42
SCALE_JITTER = 0.06
SHIFT = 0.025
WORKERS = 7
AHEAD = 32
ALPHA_MIN, ALPHA_SPAN = 1.0, 99.0
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """Tight central crop at full resolution, rotated (sub-square cut first), resized to INPUT_PX, uint8."""
    im = img if img.mode == "RGB" else img.convert("RGB")
    w, h = im.size
    side = CROP_FRAC * min(w, h) * scale
    cx, cy = w / 2.0, h / 2.0
    if train:
        side *= rng.uniform(1 - SCALE_JITTER, 1 + SCALE_JITTER)
        cx += rng.uniform(-SHIFT, SHIFT) * w
        cy += rng.uniform(-SHIFT, SHIFT) * h
        angle = rng.uniform(0.0, 360.0)
    half = int(math.ceil(side / 2.0 * 1.4143)) + 2
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    sub = im.crop((x0, y0, x0 + 2 * half, y0 + 2 * half))
    if angle:
        sub = sub.rotate(angle, resample=Image.BILINEAR)
    lx, ly = cx - x0, cy - y0
    box = (lx - side / 2.0, ly - side / 2.0, lx + side / 2.0, ly + side / 2.0)
    out = np.asarray(sub.resize((INPUT_PX, INPUT_PX), Image.BILINEAR, box=box), dtype=np.uint8)
    if train:
        if rng.random() < 0.5:
            out = out[:, ::-1]
        if rng.random() < 0.5:
            out = out[::-1]
    return np.ascontiguousarray(out)


# --- loader processes ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, rows


def batches(pool, n_rows):
    rng = np.random.default_rng(0)
    pending = deque()

    def rows():
        while True:
            order = rng.permutation(n_rows)
            for lo in range(0, n_rows - BATCH + 1, BATCH):
                yield order[lo:lo + BATCH]

    source = rows()
    while True:
        while len(pending) < AHEAD:
            pending.append(pool.apply_async(_load_batch, (next(source),)))
        yield pending.popleft().get()


def lr_factor(path):
    m = re.search(r"downsampling_block_(\d)", path)
    if m:
        return LAYER_DECAY ** (4 - (int(m.group(1)) + 1))
    m = re.search(r"stage_(\d)", path)
    if m:
        return LAYER_DECAY ** (4 - int(m.group(1)))
    if "stem" in path:
        return LAYER_DECAY ** 5
    return 1.0


def train(ctx):
    import jax
    import jax.numpy as jnp
    import keras
    from jax.scipy.special import gammaln

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    # question structure and vote counts
    qnames = list(ctx.questions.keys())
    qidx = np.concatenate([np.full(len(ctx.questions[q]), i) for i, q in enumerate(qnames)]).astype(int)
    n_out = len(qidx)
    G = np.zeros((n_out, len(qnames)), np.float32)
    G[np.arange(n_out), qidx] = 1.0
    GG = G @ G.T
    targets = np.asarray(split.targets, np.float32)
    votes = np.asarray(split.votes, np.float32)
    counts = np.rint(np.nan_to_num(targets, nan=0.0) * votes[:, qidx]).astype(np.float32)

    # bias: alpha_i about 20 * mean fraction, inside 1..100
    means = np.clip(np.asarray(ctx.answer_means, np.float64), 1e-3, 1 - 1e-3)
    alpha0 = np.clip(means * 20.0, 1.05, 99.0)
    p0 = (alpha0 - ALPHA_MIN) / ALPHA_SPAN
    bias0 = np.log(p0 / (1 - p0)).astype(np.float32)

    keras.mixed_precision.set_global_policy("mixed_float16")
    base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet",
                                           input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg",
                                           include_preprocessing=True)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(base.output)
    x = keras.layers.Dropout(0.2, name="head_drop")(x)
    out = keras.layers.Dense(n_out, dtype="float32", name="head_out",
                             bias_initializer=keras.initializers.Constant(bias0))(x)
    model = keras.Model(base.input, out, name="convnext_tiny_dirichlet")

    Gj = jnp.asarray(G)

    def dirichlet_multinomial_nll(y_true, y_pred):
        k = jnp.asarray(y_true, jnp.float32)
        z = jnp.asarray(y_pred, jnp.float32)
        alpha = ALPHA_MIN + ALPHA_SPAN * jax.nn.sigmoid(z)
        A = alpha @ Gj
        N = k @ Gj
        per_q = gammaln(N + 1.0) + gammaln(A) - gammaln(N + A)
        per_a = gammaln(k + alpha) - gammaln(alpha) - gammaln(k + 1.0)
        return -jnp.mean(jnp.sum(per_q, -1) + jnp.sum(per_a, -1))

    class LayerwiseAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            return super().update_step(gradient, variable, learning_rate * lr_factor(variable.path))

    opt = LayerwiseAdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=dirichlet_multinomial_nll)

    @jax.jit
    def _ema_update_impl(e, w, d):
        return [ei * d + wi.astype(ei.dtype) * (1.0 - d) for ei, wi in zip(e, w)]

    ema_update = jax.jit(lambda e, w, d: _ema_update_impl(e, w, d), donate_argnums=(0,))

    tv = model.trainable_variables
    t_avail = max(1.0, ctx.time_left() - STOP_MARGIN)
    steps, t_first, ema, decay = 0, None, None, 0.99
    while ctx.time_left() > STOP_MARGIN:
        frac = min(1.0, max(0.0, 1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail))
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = lr
        xb, rows = next(feed)
        yb = counts[rows]
        model.reset_metrics()
        logs = model.train_on_batch(xb.astype(np.float32), yb, return_dict=True)
        ctx.step(len(xb), float(logs["loss"]))
        steps += 1
        if steps == 1:
            t_first = time.time()
        if ema is None:
            if frac >= EMA_START and steps > 10:
                rate = (steps - 1) / max(time.time() - t_first, 1e-3)
                total_est = steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
                window = max(20.0, EMA_WINDOW * total_est)
                decay = 1.0 - 1.0 / window
                ema = [jnp.array(v.value, copy=True) for v in tv]
        else:
            ema = ema_update(ema, [v.value for v in tv], jnp.float32(decay))
    pool.terminate()

    if ema is not None:
        for v, e in zip(tv, ema):
            v.assign(e)

    def to_fractions(z):
        z = np.asarray(z, np.float64)
        alpha = ALPHA_MIN + ALPHA_SPAN / (1.0 + np.exp(-z))
        return alpha / (alpha @ GG)

    def dihedral(x):
        views = []
        for k in range(4):
            r = np.rot90(x, k, axes=(1, 2))
            views.append(r)
            views.append(r[:, :, ::-1])
        return np.concatenate(views).astype(np.float32)

    def predict(images):
        n = len(images)
        rgb = [im.convert("RGB") for im in images]
        total = np.zeros((n, n_out), np.float64)
        n_views = 0
        for angle in TTA_ANGLES:
            for scale in TTA_SCALES:
                xa = np.stack([preprocess(im, False, angle=angle, scale=scale) for im in rgb])
                if n < BATCH:
                    xa = np.concatenate([xa, np.zeros((BATCH - n,) + xa.shape[1:], np.uint8)])
                z = model.predict_on_batch(dihedral(xa))
                f = to_fractions(z).reshape(8, BATCH, n_out)
                total += f.sum(0)[:n]
                n_views += 8
        return np.clip(total / n_views, 0.0, 1.0).astype(np.float32)

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))
    return {"predict": predict, "model": model}
