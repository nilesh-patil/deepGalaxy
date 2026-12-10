"""Rung: the vote-count loss of the morphology literature on the best ConvNeXtTiny recipe.

Base: candidate a5a1072f4ece (rebuilt from its description, together with the 96-view dense TTA
that was measured on it). The recipe is kept whole:
  * keras.applications ConvNeXtTiny, ImageNet weights, 160 px, include_preprocessing (0..255 input),
    mixed_float16. Head: LayerNormalization (float32) -> Dropout 0.2 -> Dense(30, float32).
  * loader: 7 spawn workers, full-resolution decode (no draft), tight central 50% crop with +-6%
    scale jitter and +-2.5% centre shift; a sub-square just large enough is cut first and rotated
    by a uniform 0..360 degree angle (bilinear), then resized to 160 px; random h/v flips; uint8.
  * AdamW (weight decay 0.05, no decay on bias / gamma / beta / layer scale), layer-wise LR decay
    0.75 per ConvNeXt stage (stem 0.75^5, head 1), peak 4e-4, short warm-up, cosine to zero on
    the wall clock.
  * EMA of the trainable weights (never of normalisation statistics) from half the run, window
    10% of the estimated total steps, used for prediction.
  * prediction: 4 rotation angles (0, 22.5, 45, 67.5) x 3 crop scales (0.95, 1.0, 1.05) x 8
    dihedral views = 96 views, averaged.

The ONE step: the loss. Instead of masked MSE on sigmoid fractions, the head gives, per answer, a
Dirichlet concentration alpha = 1 + 99 * sigmoid(z), and the loss is the negative log-likelihood
of the vote COUNTS under a Dirichlet-multinomial per question, summed over the 10 questions
(arXiv:2102.08414). Counts are round(fraction * votes of the question). A question nobody was asked
(N = 0) contributes exactly zero to loss and gradient, and questions with few votes weigh less. The
terms that do not depend on alpha are dropped, and the sum is divided by a constant 30 (only a scale
for numerics under float16 loss scaling; Adam is insensitive to it). Predicted fraction:
alpha_i / sum of alpha over the answers of the same question, so per question the outputs sum to 1.
The bias of the output layer starts at alpha_i = 1 + 30 * (mean training fraction of answer i).
TTA averages the fractions, not the concentrations. Earlier the same loss tied MSE on
EfficientNetV2B0 (0.1799 both); this rung measures it on the strongest backbone and pipeline.
"""

import math
import multiprocessing
import os
import re
import time
from collections import deque

import numpy as np

IDEA = "Dirichlet-multinomial NLL on vote counts (per-question concentrations, fraction = alpha/sum) instead of masked MSE, on the best ConvNeXtTiny 160 px recipe with layer decay, EMA and 96-view TTA"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add zero)"

BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.035
CROP_FRAC = 0.50
SHIFT_FRAC = 0.025
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 80
EMA_START = 0.5
EMA_WINDOW = 0.10
LOSS_NORM = 1.0 / 30.0
ALPHA_MIN = 1.0
ALPHA_SPAN = 99.0
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)


def make_view(img, angle, side, dx, dy):
    """RGB PIL image -> (INPUT_PX, INPUT_PX, 3) uint8: rotated crop of side `side` centred at centre+(dx,dy)."""
    from PIL import Image

    w, h_img = img.size
    cx, cy = w // 2, h_img // 2
    h = int(math.ceil((side / 2.0 + max(abs(dx), abs(dy))) * 1.4143 + 2))
    h = min(h, cx, cy)
    sub = img.crop((cx - h, cy - h, cx + h, cy + h))
    if angle:
        sub = sub.rotate(float(angle), resample=Image.BILINEAR)
    half = side / 2.0
    box = (h + dx - half, h + dy - half, h + dx + half, h + dy + half)
    out = sub.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=box)
    return np.asarray(out, dtype=np.uint8)


def preprocess_train(img, rng):
    if img.mode != "RGB":
        img = img.convert("RGB")
    s = min(img.size)
    side = CROP_FRAC * s * (1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER)))
    dx = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    dy = float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    x = make_view(img, float(rng.uniform(0.0, 360.0)), side, dx, dy)
    if rng.integers(0, 2):
        x = x[:, ::-1]
    if rng.integers(0, 2):
        x = x[::-1]
    return np.ascontiguousarray(x)


# --- loader processes ---
_SPLIT = None
_QIDX = None


def _init_worker(split, qidx):
    global _SPLIT, _QIDX
    _SPLIT = split
    _QIDX = qidx


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess_train(_SPLIT.image(int(i)), rng) for i in rows])
    t = _SPLIT.targets[rows]
    v = _SPLIT.votes[rows][:, _QIDX].astype(np.float32)
    k = np.where(np.isfinite(t), np.rint(np.nan_to_num(t) * v), 0.0).astype(np.float32)
    return x, k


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


def question_index(questions):
    qidx = []
    for q, answers in enumerate(questions.values()):
        qidx.extend([q] * len(answers))
    return np.asarray(qidx, np.int64)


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


def build_model(answer_means):
    import keras

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    m = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    p = np.clip(30.0 * m / ALPHA_SPAN, 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    x = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                           bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    out = keras.layers.Rescaling(scale=ALPHA_SPAN, offset=ALPHA_MIN, dtype="float32", name="alpha")(x)
    return keras.Model(inp, out, name="convnext_tiny_dirichlet")


def _dihedral(x):
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        views.append(r)
        views.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(views, axis=0))


def train(ctx):
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import gammaln
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    qidx = question_index(ctx.questions)
    n_q = int(qidx.max()) + 1
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, qidx))
    feed = batches(pool, len(split))

    qmat_np = np.zeros((30, n_q), np.float32)
    qmat_np[np.arange(30), qidx] = 1.0
    qmat = jnp.asarray(qmat_np)

    def dirichlet_multinomial_nll(y_true, y_pred):
        alpha = jnp.asarray(y_pred, jnp.float32)
        k = jnp.asarray(y_true, jnp.float32)
        a_sum = alpha @ qmat
        n_sum = k @ qmat
        per_q = gammaln(a_sum) - gammaln(n_sum + a_sum)
        per_a = gammaln(k + alpha) - gammaln(alpha)
        ll = jnp.sum(per_q, axis=-1) + jnp.sum(per_a, axis=-1)
        return -jnp.mean(ll) * LOSS_NORM

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)

    factors = {v.path: lr_factor(v.path) for v in model.trainable_variables}
    n_dec = sum(1 for f in factors.values() if f != 1.0)
    print(f"layer decay applied to {n_dec} of {len(factors)} trainable variables", flush=True)

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = factors.get(variable.path, 1.0)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception as e:
        print("exclude_from_weight_decay failed:", e, flush=True)
    model.compile(optimizer=opt, loss=dirichlet_multinomial_nll)

    from functools import partial

    @partial(jax.jit, donate_argnums=(0,))
    def ema_step(e, w, d):
        return [a * d + b.astype(a.dtype) * (1.0 - d) for a, b in zip(e, w)]

    tvars = model.trainable_variables
    ema = None
    decay = None
    step = 0
    first_t = None
    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, k = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), k, return_dict=True)
        step += 1
        ctx.step(len(x), float(logs["loss"]))
        if first_t is None:
            first_t = time.time()
            first_step = step
        if ema is None:
            if frac >= EMA_START:
                elapsed = max(time.time() - first_t, 1e-3)
                rate = max(step - first_step, 1) / elapsed
                total = step + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
                window = max(20.0, EMA_WINDOW * total)
                decay = jnp.float32(1.0 - 1.0 / window)
                ema = [jnp.copy(v.value) for v in tvars]
                print(f"EMA start at step {step}, est. total {total:.0f}, window {window:.0f}", flush=True)
        else:
            ema = ema_step(ema, [v.value for v in tvars], decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def to_frac(alpha):
        a_sum = alpha @ qmat_np.astype(np.float64)
        denom = a_sum @ qmat_np.T.astype(np.float64)
        return alpha / np.maximum(denom, 1e-9)

    def predict(images):
        imgs = [im if im.mode == "RGB" else im.convert("RGB") for im in images]
        n = len(imgs)
        acc = np.zeros((BATCH, 30), np.float64)
        n_views = 0
        for angle in TTA_ANGLES:
            for sc in TTA_SCALES:
                x = np.stack([make_view(im, angle, CROP_FRAC * min(im.size) * sc, 0.0, 0.0)
                              for im in imgs]).astype(np.float32)
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                alpha = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
                acc += to_frac(alpha).reshape(8, BATCH, 30).sum(0)
                n_views += 8
        return np.clip(acc / n_views, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
