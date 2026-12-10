"""Rung: the Dirichlet-multinomial loss on vote counts, on top of the best ConvNeXtTiny recipe.

Base: a5a1072f4ece (ImageNet ConvNeXtTiny at 160 px, full-res tight crop, layer-wise LR decay, EMA),
rebuilt from its description, together with the parts the later rungs added to it: the 96-view
dense test-time augmentation and the 42% crop with rotation applied to a sub-square. This rebuild
reproduces the best recipe as described. The ONE named step is the training loss:

  before: masked mean squared error on the vote fractions (30 sigmoid outputs)
  now:    per question the negative log-likelihood of the volunteers' vote COUNTS under a
          Dirichlet-multinomial whose concentrations come from the network
          (alpha = 1 + 99 * sigmoid(z), squashed to 1..100), summed over the 10 questions and
          divided by the number of votes in the batch. A question that was not asked has N = 0
          votes and adds exactly nothing to the loss or gradient, so no mask is needed, and a
          question with few votes weighs less than one with many. Predicted fraction:
          alpha_i / sum(alpha) within the question.

This loss is from the 2022 morphology paper (arXiv:2102.08414). On EfficientNetV2B0 it tied MSE
(0.1799 both). The per-question softmax multinomial on ConvNeXtTiny scored 0.1756, without TTA,
EMA or LLRD. So this rung asks a different question: whether the Dirichlet loss helps the full
modern recipe. Its uncertainty-aware weighting may matter most on the noisy, rarely asked
questions (bulge-shape, spiral-winding, arm count), which dominate the error.

Recipe (unchanged from the best rung):
* Model: keras.applications ConvNeXtTiny, ImageNet weights, 160 px, include_preprocessing
  (0..255 input), global average pooling; head LayerNorm (float32) -> Dropout 0.2 -> Dense 30
  (float32). mixed_float16.
* Loader: 7 spawn workers. Full-resolution decode. Crop side 42% of the frame, +-6% scale jitter,
  +-2.5% centre shift. A sub-square just large enough is cut first and rotated by a uniform 0-360
  degree angle (bilinear), then the crop box is resized to 160 px. Random h/v flips. Output uint8.
  The workers also turn fractions and per-question vote totals into vote counts.
* AdamW, weight decay 0.05 (not on bias/gamma/beta/layer scale), peak LR 4e-4. Layer-wise decay
  x0.75 per ConvNeXt stage: stage s gets 0.75^(4-s), downsampling block d gets 0.75^(3-d), the
  stem gets 0.75^5 and the head gets 1. Short warm-up, then cosine to zero on the wall clock.
* EMA of the trainable weights only (never normalisation statistics). It starts at half the run
  and its window is 10% of the estimated total steps. Prediction uses the EMA weights.
* Prediction: 4 PIL base angles (0, 22.5, 45, 67.5) x 3 crop scales (0.95, 1.0, 1.05) x 8
  dihedral views = 96 views. The vote fractions are averaged over the views. Each call is one
  compiled shape of 512 images.
"""

import math
import multiprocessing
import os
import re
import time
from collections import deque

import numpy as np

IDEA = "best ConvNeXtTiny recipe (42% full-res crop, layer-wise LR decay, EMA, 96-view TTA) with masked MSE replaced by the Dirichlet-multinomial likelihood of the vote counts"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts per question (alpha = 1 + 99*sigmoid), summed over questions, per vote"

BATCH = 64
PEAK_LR = 4e-4
WEIGHT_DECAY = 0.05
LAYER_DECAY = 0.75
WARMUP_FRAC = 0.03
CROP_FRAC = 0.42
SHIFT_FRAC = 0.025
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 85
EMA_START = 0.5
EMA_WINDOW_FRAC = 0.10
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)
ALPHA_MAX = 100.0


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """PIL image -> (INPUT_PX, INPUT_PX, 3) uint8: full-res tight crop, rotation on a sub-square."""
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
    half_sub = int(math.ceil((side / 2.0 + max(abs(dx), abs(dy))) * 1.415 + 2))
    cx, cy = int(round(w / 2.0)), int(round(h / 2.0))
    sub = img.crop((cx - half_sub, cy - half_sub, cx + half_sub, cy + half_sub))
    if angle:
        sub = sub.rotate(float(angle), resample=Image.BILINEAR)
    c = float(half_sub)
    half = side / 2.0
    box = (c + dx - half, c + dy - half, c + dx + half, c + dy + half)
    out = sub.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=box)
    x = np.asarray(out, dtype=np.uint8)
    if train:
        if rng.integers(0, 2):
            x = x[:, ::-1]
        if rng.integers(0, 2):
            x = x[::-1]
    return np.ascontiguousarray(x)


# --- loader processes ---
_SPLIT = None
_ANS_Q = None


def _init_worker(split, ans_q):
    global _SPLIT, _ANS_Q
    _SPLIT = split
    _ANS_Q = np.asarray(ans_q, np.int64)


def _counts(targets, votes, ans_q):
    """Vote counts per answer: round(fraction * votes of its question); 0 where not asked."""
    t = np.nan_to_num(np.asarray(targets, np.float64), nan=0.0)
    v = np.asarray(votes, np.float64)[:, ans_q]
    return np.round(t * v).astype(np.float32)


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    k = _counts(_SPLIT.targets[rows], _SPLIT.votes[rows], _ANS_Q)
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


def make_loss(slices):
    def dirichlet_multinomial(y_true, y_pred):
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import gammaln

        k = jnp.asarray(y_true, jnp.float32)
        z = jnp.asarray(y_pred, jnp.float32)
        alpha = 1.0 + (ALPHA_MAX - 1.0) * jax.nn.sigmoid(z)
        total = 0.0
        for lo, hi in slices:
            a = alpha[:, lo:hi]
            kk = k[:, lo:hi]
            big_a = jnp.sum(a, axis=-1)
            n = jnp.sum(kk, axis=-1)
            ll = (gammaln(n + 1.0) - jnp.sum(gammaln(kk + 1.0), axis=-1)
                  + gammaln(big_a) - gammaln(n + big_a)
                  + jnp.sum(gammaln(kk + a) - gammaln(a), axis=-1))
            total = total - jnp.sum(ll)
        return total / jnp.maximum(jnp.sum(k), 1.0)

    return dirichlet_multinomial


def to_fractions(z, slices):
    """Logits (..., 30) -> per-question fractions alpha_i / sum(alpha)."""
    alpha = 1.0 + (ALPHA_MAX - 1.0) / (1.0 + np.exp(-z))
    out = np.empty_like(alpha)
    for lo, hi in slices:
        a = alpha[..., lo:hi]
        out[..., lo:hi] = a / a.sum(-1, keepdims=True)
    return out


def build_model(answer_means):
    import keras

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    # start with concentrations roughly proportional to the mean fractions
    p = np.asarray(answer_means, np.float64)
    q = np.clip(30.0 * p / (ALPHA_MAX - 1.0), 1e-3, 1 - 1e-3)
    bias = np.log(q / (1 - q)).astype(np.float32)
    out = keras.layers.Dense(30, dtype="float32", name="answers",
                             bias_initializer=keras.initializers.Constant(bias))(x)
    return keras.Model(inp, out, name="convnext_tiny_dirichlet")


def layer_factor(path):
    m = re.search(r"downsampling_block_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - (int(m.group(1)) + 1))
    m = re.search(r"stage_(\d+)", path)
    if m:
        return LAYER_DECAY ** (4 - int(m.group(1)))
    if "stem" in path:
        return LAYER_DECAY ** 5
    return 1.0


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
    import keras

    keras.utils.set_random_seed(0)

    names = list(ctx.questions.keys())
    slices, ans_q, lo = [], [], 0
    for qi, qname in enumerate(names):
        n_ans = len(ctx.questions[qname])
        slices.append((lo, lo + n_ans))
        ans_q += [qi] * n_ans
        lo += n_ans
    assert lo == 30, lo

    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(
        WORKERS, initializer=_init_worker, initargs=(split, np.asarray(ans_q, np.int64)))
    feed = batches(pool, len(split))

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def __init__(self, **kw):
            super().__init__(**kw)
            self._lr_factors = {}

        def update_step(self, gradient, variable, learning_rate):
            path = getattr(variable, "path", variable.name)
            f = self._lr_factors.get(path)
            if f is None:
                f = layer_factor(path)
                self._lr_factors[path] = f
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)

    factors = [layer_factor(getattr(v, "path", v.name)) for v in model.trainable_variables]
    print("layer decay groups:", {round(f, 4): factors.count(f) for f in sorted(set(factors))}, flush=True)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception as e:
        print("exclude_from_weight_decay failed:", e, flush=True)
    model.compile(optimizer=opt, loss=make_loss(slices))

    ema_fn = jax.jit(
        lambda e, w, d: [a * d + b.astype(a.dtype) * (1.0 - d) for a, b in zip(e, w)],
        donate_argnums=(0,))
    tvars = model.trainable_variables
    ema = None
    ema_decay = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    steps = 0
    t_first = None
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, k = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), k, return_dict=True)
        steps += 1
        ctx.step(len(x), float(logs["loss"]))
        if t_first is None:
            t_first = time.time()
        if ema is None and frac >= EMA_START and steps > 1:
            rate = (steps - 1) / max(time.time() - t_first, 1e-3)
            total_est = steps + rate * max(ctx.time_left() - STOP_MARGIN, 0.0)
            window = max(20.0, EMA_WINDOW_FRAC * total_est)
            ema_decay = jnp.float32(1.0 - 1.0 / window)
            ema = [jnp.array(v.value) for v in tvars]
            print(f"EMA from step {steps}, window {window:.0f} of ~{total_est:.0f} steps", flush=True)
        elif ema is not None:
            ema = ema_fn(ema, [v.value for v in tvars], ema_decay)
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        n = len(images)
        acc = np.zeros((n, 30), np.float64)
        views = 0
        for ang in TTA_ANGLES:
            for sc in TTA_SCALES:
                x = np.stack([preprocess(im, False, None, ang, sc) for im in images]).astype(np.float32)
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                z = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30)
                acc += to_fractions(z, slices).sum(0)[:n]
                views += 8
        return np.clip(acc / views, 0.0, 1.0)

    return {"predict": predict, "model": model}
