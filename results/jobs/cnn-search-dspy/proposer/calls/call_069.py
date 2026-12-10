"""Rung: the vote-count likelihood of the 2022 morphology paper on the best ConvNeXtTiny recipe.

Base: a5a1072f4ece (ImageNet ConvNeXtTiny, 160 px, tight 50 % central crop decoded at full
resolution, head LayerNorm, layer-wise LR decay, EMA of the weights), rebuilt from its
description, with the 96-view dense test-time average of the follow-up rung (4 PIL base
angles 0/22.5/45/67.5 x 8 dihedral views x crop scales 0.95/1.0/1.05). Every one of these
parts is kept as described.

The ONE step: the training loss. Instead of masked MSE on the vote fractions with 30 sigmoid
outputs, each output is a Dirichlet concentration alpha = 1 + 99 sigmoid(z), and the loss is
the negative Dirichlet-multinomial log-likelihood of the vote COUNTS, summed over the 10
questions and averaged over the batch (arXiv:2102.08414):
    log p(k | alpha, N) = lgamma(A) - lgamma(N + A) + sum_i [lgamma(k_i + alpha_i) - lgamma(alpha_i)]
    (+ terms that do not depend on alpha), A = sum of the question's alpha, N = sum of its k.
Counts are k = round(fraction * votes of the question); an unasked question has N = 0 and
adds exactly nothing to loss and gradient, so no mask is needed. Questions with few votes
weigh less, which should reduce the noise from low-vote targets of the hard deep questions
(bulge shape, winding, arm count). The prediction is alpha_i / A per question, averaged over
the 96 views. On EfficientNetV2B0 with the old loader this loss tied with MSE (0.1799); this
rung measures it on the strongest backbone and recipe.

Schedule as in the base: head peak LR 4e-4, x0.75 per ConvNeXt stage going down, stem
0.75^5, warm-up 4 %, wall-clock cosine; AdamW wd 0.05; EMA from half the run over a window
of about 10 % of the estimated steps, trainable weights only (ConvNeXt has no batch norm).
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "Dirichlet-multinomial likelihood of the vote counts (alpha = 1 + 99 sigmoid, per question, unasked questions drop out) instead of masked MSE, on the best ConvNeXtTiny 160 px recipe with layer decay, EMA and 96-view TTA"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (alpha = 1 + 99 sigmoid)"

BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.50
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 80
EMA_START = 0.5
EMA_WINDOW = 0.10
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """PIL image (full resolution) -> (INPUT_PX, INPUT_PX, 3) uint8."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s * scale
    cx = cy = s / 2.0
    if train:
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        angle = float(rng.uniform(0.0, 360.0))
    half = side / 2.0
    if angle != 0.0:
        hw = int(math.ceil(half * 1.415)) + 2
        ox0 = int(round(cx)) - hw
        oy0 = int(round(cy)) - hw
        patch = img.crop((ox0, oy0, ox0 + 2 * hw, oy0 + 2 * hw))
        patch = patch.rotate(angle, resample=Image.BILINEAR)
        pc = float(hw)
        out = patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                           box=(pc - half, pc - half, pc + half, pc + half))
    else:
        out = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                         box=(cx - half, cy - half, cx + half, cy + half))
    x = np.asarray(out, dtype=np.uint8)
    if train:
        if rng.integers(0, 2):
            x = x[:, ::-1]
        if rng.integers(0, 2):
            x = x[::-1]
    return np.ascontiguousarray(x)


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, rows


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


def question_matrix(questions):
    """(30, n_questions) one-hot matrix: answer -> its question, in output order."""
    qidx = []
    for qi, (_, answers) in enumerate(questions.items()):
        qidx.extend([qi] * len(answers))
    qidx = np.asarray(qidx, np.int64)
    Q = np.zeros((len(qidx), len(questions)), np.float32)
    Q[np.arange(len(qidx)), qidx] = 1.0
    return Q, qidx


def build_model(answer_means):
    import keras

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    # start at alpha_i = 1 + 20 * mean fraction (sigmoid = 0.2 * mean)
    m = np.clip(0.2 * np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(m / (1 - m)).astype(np.float32)
    out = keras.layers.Dense(30, activation=None, dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_dirichlet"), backbone


def layer_factors(backbone):
    factors = {}
    n_matched = 0
    for v in backbone.trainable_variables:
        path = v.path
        f = None
        m = re.search(r"stage_(\d+)", path)
        if m:
            f = LAYER_DECAY ** (4 - int(m.group(1)))
        else:
            m = re.search(r"downsampling_block_(\d+)", path)
            if m:
                f = LAYER_DECAY ** (4 - (int(m.group(1)) + 1))
            elif "stem" in path:
                f = LAYER_DECAY ** 5
        if f is not None:
            factors[path] = float(f)
            n_matched += 1
    print(f"layer decay: {n_matched} of {len(backbone.trainable_variables)} backbone variables matched")
    return factors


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
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    Q, qidx = question_matrix(ctx.questions)
    targets = np.asarray(split.targets, np.float32)
    votes = np.asarray(split.votes, np.float32)
    counts = np.rint(np.nan_to_num(targets, nan=0.0) * votes[:, qidx]).astype(np.float32)
    counts[~np.isfinite(targets)] = 0.0
    Qj = jnp.asarray(Q)

    def dirichlet_multinomial_nll(y_true, y_pred):
        k = jnp.asarray(y_true, jnp.float32)
        z = jnp.asarray(y_pred, jnp.float32)
        alpha = 1.0 + 99.0 * jax.nn.sigmoid(z)
        A = alpha @ Qj
        N = k @ Qj
        per_q = gammaln(A) - gammaln(N + A)
        per_a = gammaln(k + alpha) - gammaln(alpha)
        ll = jnp.sum(per_q, axis=-1) + jnp.sum(per_a, axis=-1)
        return -jnp.mean(ll)

    keras.mixed_precision.set_global_policy("mixed_float16")
    model, backbone = build_model(ctx.answer_means)
    factors = layer_factors(backbone)

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def __init__(self, lr_factors, **kw):
            super().__init__(**kw)
            self._lr_factors = lr_factors

        def update_step(self, gradient, variable, learning_rate):
            f = self._lr_factors.get(variable.path, 1.0)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(factors, learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=dirichlet_multinomial_nll)

    def _ema_fn(ema, params, decay):
        return [e * decay + (1.0 - decay) * p.astype(jnp.float32) for e, p in zip(ema, params)]

    ema_update = jax.jit(_ema_fn, donate_argnums=(0,))

    tvars = model.trainable_variables
    ema = None
    decay = 0.99
    step = 0
    rate_mark = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, rows = next(feed)
        y = counts[rows]
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        step += 1
        ctx.step(len(x), float(logs["loss"]))

        if step == 20:
            rate_mark = (ctx.time_left(), step)
        if frac >= EMA_START:
            if ema is None:
                total_steps = None
                if rate_mark is not None:
                    dt = rate_mark[0] - ctx.time_left()
                    if dt > 1.0:
                        total_steps = (step - rate_mark[1]) / dt * t_avail
                if total_steps is None:
                    total_steps = 2.0 * step
                window = max(20.0, EMA_WINDOW * total_steps)
                decay = float(1.0 - 1.0 / window)
                ema = [jnp.array(v.value, dtype=jnp.float32) for v in tvars]
            else:
                ema = ema_update(ema, [v.value for v in tvars], jnp.float32(decay))
    pool.terminate()

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def to_fractions(z):
        alpha = 1.0 + 99.0 / (1.0 + np.exp(-z))
        A = alpha @ Q
        return alpha / (A @ Q.T)

    def predict(images):
        n = len(images)
        acc = np.zeros((n, 30), np.float64)
        n_views = 0
        for angle in TTA_ANGLES:
            for scale in TTA_SCALES:
                x = np.stack([preprocess(im, False, None, angle, scale) for im in images]).astype(np.float32)
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                z = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
                f = to_fractions(z).reshape(8, BATCH, 30).mean(0)[:n]
                acc += f
                n_views += 1
        return np.clip(acc / n_views, 0.0, 1.0)

    return {"predict": predict, "model": model}
