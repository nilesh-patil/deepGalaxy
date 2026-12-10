"""Rung: the vote-count likelihood of the morphology literature, on the full best recipe.

Base: a5a1072f4ece (ConvNeXtTiny, layer-wise LR decay, 0.1745), rebuilt from its description,
together with the 96-view dense test-time average measured on top of it (held-out 0.1784). All
parts are kept: ImageNet ConvNeXtTiny at 160 px, the tight central 50 % crop decoded at full
resolution with full rotations, flips, scale and shift jitter, the head LayerNorm, Dropout 0.2,
AdamW (weight decay 0.05) with layer-wise LR decay (head 4e-4, x0.75 per stage, stem 0.75^5),
the wall-clock warm-up and cosine schedule, the EMA of the weights from half the run (window
about 10 % of the steps, from the measured step rate), and the 96-view TTA (4 rotation angles
0/22.5/45/67.5 x 3 crop scales 0.95/1.0/1.05 x 8 dihedral views).

The one step is the loss. Instead of masked MSE on the vote fractions, every answer gets a
Dirichlet concentration alpha = 1 + 99 sigmoid(z), and the loss is the negative log-likelihood
of the vote COUNTS under a Dirichlet-multinomial per question, summed over the 10 questions
(arXiv:2102.08414):
    log p(k | alpha, N) = lgamma(N+1) - sum lgamma(k_i+1) + lgamma(A) - lgamma(N+A)
                          + sum [lgamma(k_i+alpha_i) - lgamma(alpha_i)],   A = sum alpha_i.
Counts are k = round(fraction * votes of the question). An unasked question has N = 0 and adds
exactly nothing to the loss or the gradient; questions answered by few volunteers weigh less,
which is the noise model of the labels. The predicted fraction is alpha_i / A of its question,
so the outputs of a question sum to one. The earlier test of this loss was on the weaker
EfficientNetV2B0 160 px rung (a tie at 0.1799); here it is measured on the strongest recipe.

Head bias is set so the initial alpha is about 20 x the mean training fraction (clipped to
at least 1.05), i.e. the network starts at the mean predictor with modest confidence.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "Dirichlet-multinomial likelihood of the vote counts per question (alpha = 1 + 99 sigmoid, unasked questions drop out) instead of masked MSE, on the best ConvNeXtTiny 160 px tight-crop recipe with layer-wise LR decay, EMA and 96-view TTA"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (alpha = 1 + 99 sigmoid, prediction alpha / sum alpha)"

BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
CROP_FRAC = 0.50
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 80
EMA_START = 0.5
EMA_WINDOW = 0.10
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)
ALPHA_MIN = 1.0
ALPHA_SPAN = 99.0


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """PIL image (full resolution) -> (INPUT_PX, INPUT_PX, 3) uint8."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    side = CROP_FRAC * s * scale
    cx, cy = w / 2.0, h / 2.0
    if train:
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        angle = float(rng.uniform(0.0, 360.0))
    half = side / 2.0
    if angle % 360.0 != 0.0:
        outer = int(math.ceil(side * 1.415)) + 4
        ox0 = int(round(cx - outer / 2.0))
        oy0 = int(round(cy - outer / 2.0))
        patch = img.crop((ox0, oy0, ox0 + outer, oy0 + outer))
        patch = patch.rotate(float(angle), resample=Image.BILINEAR)
        pcx, pcy = cx - ox0, cy - oy0
        out = patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                           box=(pcx - half, pcy - half, pcx + half, pcy + half))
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
    y = np.concatenate([np.asarray(_SPLIT.targets[rows], np.float32),
                        np.asarray(_SPLIT.votes[rows], np.float32)], axis=1)
    return x, y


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
    """(10, 30) one-hot: question q owns answer a."""
    q_of = []
    for qi, (_, answers) in enumerate(questions.items()):
        q_of.extend([qi] * len(answers))
    m = np.zeros((len(questions), len(q_of)), np.float32)
    m[np.asarray(q_of), np.arange(len(q_of))] = 1.0
    return m


def make_dm_loss(qmat):
    import jax.numpy as jnp
    from jax.scipy.special import gammaln

    M = jnp.asarray(qmat)
    n_ans = qmat.shape[1]

    def dm_loss(y_true, y_pred):
        y_true = jnp.asarray(y_true, jnp.float32)
        s = jnp.asarray(y_pred, jnp.float32)
        t = y_true[:, :n_ans]
        v = y_true[:, n_ans:]
        frac = jnp.where(jnp.isfinite(t), t, 0.0)
        v = jnp.where(jnp.isfinite(v), v, 0.0)
        k = jnp.round(frac * (v @ M))                       # (B, 30) counts
        alpha = ALPHA_MIN + ALPHA_SPAN * s                  # (B, 30)
        N = k @ M.T                                         # (B, 10)
        A = alpha @ M.T                                     # (B, 10)
        per_ans = gammaln(k + alpha) - gammaln(alpha) - gammaln(k + 1.0)
        per_q = gammaln(N + 1.0) + gammaln(A) - gammaln(N + A) + per_ans @ M.T
        return -jnp.mean(jnp.sum(per_q, axis=1))

    return dm_loss


def to_fractions(s, qmat):
    alpha = ALPHA_MIN + ALPHA_SPAN * np.asarray(s, np.float64)
    A = alpha @ qmat.T.astype(np.float64)
    return alpha / (A @ qmat.astype(np.float64))


def build_model(answer_means):
    import keras

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    m = np.asarray(answer_means, np.float64)
    alpha0 = np.clip(20.0 * m, 1.05, 90.0)
    p = np.clip((alpha0 - ALPHA_MIN) / ALPHA_SPAN, 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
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
    from keras import ops

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    qmat = question_matrix(ctx.questions)

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = self._lr_mult.get(variable.path, 1.0)
            if f != 1.0:
                learning_rate = ops.multiply(learning_rate, f)
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    tvars = model.trainable_variables
    opt._lr_mult = {v.path: layer_factor(v.path) for v in tvars}
    n_scaled = sum(1 for f in opt._lr_mult.values() if f != 1.0)
    print(f"layer decay: {n_scaled} of {len(tvars)} variables get a factor below 1", flush=True)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=make_dm_loss(qmat))

    def _ema_update(ema, params, decay):
        return [e * decay + (1.0 - decay) * p.astype(jnp.float32) for e, p in zip(ema, params)]

    ema_update = jax.jit(_ema_update, donate_argnums=(0,))

    ema = None
    decay = 0.99
    step = 0
    rate_mark = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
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

    def predict_chunk(images):
        n = len(images)
        acc = np.zeros((n, 30), np.float64)
        for ang in TTA_ANGLES:
            for sc in TTA_SCALES:
                x = np.stack([preprocess(im, False, angle=ang, scale=sc) for im in images]).astype(np.float32)
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
                s = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
                f = to_fractions(s, qmat).reshape(8, BATCH, 30).mean(0)
                acc += f[:n]
        return acc / (len(TTA_ANGLES) * len(TTA_SCALES))

    def predict(images):
        images = list(images)
        outs = [predict_chunk(images[i:i + BATCH]) for i in range(0, len(images), BATCH)]
        return np.clip(np.concatenate(outs, axis=0), 0.0, 1.0)

    return {"predict": predict, "model": model}
