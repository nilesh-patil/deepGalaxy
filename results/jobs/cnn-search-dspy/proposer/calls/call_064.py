"""Rung: the vote-count Dirichlet-multinomial loss on the best ConvNeXtTiny recipe.

Base: a5a1072f4ece (ConvNeXtTiny, layer-wise LR decay, EMA, tight full-resolution crop) together
with its measured dense 96-view test-time average. Its file is not shown, so the recipe is
rebuilt from its description: ImageNet ConvNeXtTiny at 160 px (include_preprocessing, 0..255
input), head LayerNorm -> Dropout 0.2 -> Dense(30, sigmoid, float32), mixed_float16; 7 spawn
loader workers decoding at full resolution, central 50 % crop with +-6 % scale jitter and +-2 %
centre shift, a sub-square cut around the centre and rotated by a uniform angle, resized to
160 px, random flips; AdamW (weight decay 0.05) with per-variable learning-rate factors
(0.75 per ConvNeXt stage going down, stem 0.75^5, head 1), peak 4e-4, wall-clock warm-up and
cosine; EMA of the trainable weights from half the run with a window of ~10 % of the steps
(decay set from the measured step rate); prediction averages 4 PIL angles x 3 crop scales x
8 dihedral views = 96 views.

The one step: the loss. Instead of masked MSE on the vote fractions, each question's outputs
are Dirichlet concentrations alpha = 1 + 99 * sigmoid, and the loss is the negative
log-likelihood of the volunteers' vote COUNTS under a Dirichlet-multinomial, summed over the
10 questions (constants in the counts dropped):
    -[ lgamma(A) - lgamma(N + A) + sum_i (lgamma(k_i + alpha_i) - lgamma(alpha_i)) ]
with A the sum of alpha over the question and N the votes it received. An unasked question has
N = 0 and contributes exactly nothing, and questions with few votes (noisy fractions, the deep
bulge / spiral questions that dominate the error) weigh less, which is the heteroscedastic
weighting MSE lacks. Counts are round(fraction * votes of the question), computed once in the
main process. The predicted fraction is alpha_i / A; the 96 TTA views average fractions.
On EfficientNetV2B0 without the later ingredients this loss tied MSE (0.1799); this rung
measures it on the strongest backbone and recipe.
"""

import math
import multiprocessing
import os
import re
from collections import deque

import numpy as np

IDEA = "Dirichlet-multinomial likelihood of the vote counts (alpha = 1 + 99 sigmoid, per question, unasked questions drop out) instead of masked MSE, on the best ConvNeXtTiny recipe with layer decay, EMA and 96-view TTA"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (alpha = 1 + 99 sigmoid)"

BATCH = 64
PEAK_LR = 4e-4
LAYER_DECAY = 0.75
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
CROP_FRAC = 0.50
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 85
EMA_START = 0.5
EMA_WINDOW = 0.10
TTA_ANGLES = (0.0, 22.5, 45.0, 67.5)
TTA_SCALES = (0.95, 1.0, 1.05)
ALPHA_MIN = 1.0
ALPHA_SPAN = 99.0


def crop_view(img, side, cx, cy, angle):
    """Square of side `side` centred at (cx, cy), rotated by `angle` degrees, as INPUT_PX uint8 PIL."""
    from PIL import Image

    half = side / 2.0
    if angle == 0.0:
        return img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                          box=(cx - half, cy - half, cx + half, cy + half))
    h = int(math.ceil(half * 1.415)) + 2
    ox0 = int(math.floor(cx)) - h
    oy0 = int(math.floor(cy)) - h
    patch = img.crop((ox0, oy0, ox0 + 2 * h, oy0 + 2 * h))
    pcx, pcy = cx - ox0, cy - oy0
    patch = patch.rotate(float(angle), resample=Image.BILINEAR, center=(pcx, pcy))
    return patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                        box=(pcx - half, pcy - half, pcx + half, pcy + half))


def preprocess(img, train, rng=None, angle=0.0, scale=1.0):
    """PIL image (full resolution) -> (INPUT_PX, INPUT_PX, 3) uint8."""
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
    x = np.asarray(crop_view(img, side, cx, cy, angle), dtype=np.uint8)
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
    """(30, 10) one-hot: answer -> its question, in the output order."""
    q_index = []
    for qi, (_, answers) in enumerate(questions.items()):
        q_index.extend([qi] * len(answers))
    q_index = np.asarray(q_index, np.int64)
    m = np.zeros((len(q_index), len(questions)), np.float32)
    m[np.arange(len(q_index)), q_index] = 1.0
    return m, q_index


def make_dirichlet_loss(qmat):
    def dirichlet_multinomial_nll(y_true, y_pred):
        import jax.numpy as jnp
        from jax.scipy.special import gammaln

        m = jnp.asarray(qmat)
        k = jnp.asarray(y_true, jnp.float32)
        alpha = ALPHA_MIN + ALPHA_SPAN * jnp.asarray(y_pred, jnp.float32)
        n_q = k @ m
        a_q = alpha @ m
        per_q = gammaln(a_q) - gammaln(n_q + a_q)
        per_a = gammaln(k + alpha) - gammaln(alpha)
        ll = jnp.sum(per_q, axis=-1) + jnp.sum(per_a, axis=-1)
        return -jnp.mean(ll)

    return dirichlet_multinomial_nll


def lr_factor(path):
    m = re.search(r"downsampling_(?:block|layernorm|conv)_(\d+)", path)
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
    # start with alpha_i = 1 + 50 * mean fraction, so the initial fractions follow the means
    s0 = np.clip(50.0 * np.asarray(answer_means, np.float64) / ALPHA_SPAN, 1e-3, 1 - 1e-3)
    bias = np.log(s0 / (1 - s0)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_dirichlet")


def _dihedral(x):
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        views.append(r)
        views.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(views, axis=0)).astype(np.float32)


def train(ctx):
    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    qmat, q_index = question_matrix(ctx.questions)
    targets = np.asarray(split.targets, np.float32)
    votes = np.asarray(split.votes, np.float32)
    counts = np.round(np.nan_to_num(targets, nan=0.0) * votes[:, q_index]).astype(np.float32)
    counts[~np.isfinite(targets)] = 0.0
    group = qmat @ qmat.T   # (30, 30): sums alpha over the answer's question

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)

    class LayerDecayAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            f = lr_factor(variable.path)
            if f != 1.0:
                learning_rate = learning_rate * f
            return super().update_step(gradient, variable, learning_rate)

    opt = LayerDecayAdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    tvars = model.trainable_variables
    n_decayed = sum(1 for v in tvars if lr_factor(v.path) != 1.0)
    print(f"layer decay: {n_decayed} of {len(tvars)} variables get a factor below 1", flush=True)
    model.compile(optimizer=opt, loss=make_dirichlet_loss(qmat))

    def _ema_update(ema, params, decay):
        return [e * decay + (1.0 - decay) * p.astype(jnp.float32) for e, p in zip(ema, params)]

    ema_update = jax.jit(_ema_update, donate_argnums=(0,))

    ema = None
    decay = 0.99
    step = 0
    mark = None
    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, rows = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), counts[rows], return_dict=True)
        step += 1
        ctx.step(len(x), float(logs["loss"]))

        if step == 20:
            mark = (ctx.time_left(), step)
        if frac >= EMA_START:
            if ema is None:
                total_steps = 2.0 * step
                if mark is not None:
                    dt = mark[0] - ctx.time_left()
                    if dt > 1.0:
                        total_steps = (step - mark[1]) / dt * t_avail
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

    def to_fractions(s):
        alpha = ALPHA_MIN + ALPHA_SPAN * np.asarray(s, np.float64)
        return alpha / (alpha @ group)

    def predict(images):
        imgs = [im if im.mode == "RGB" else im.convert("RGB") for im in images]
        n = len(imgs)
        acc = np.zeros((BATCH, 30), np.float64)
        n_views = 0
        for angle in TTA_ANGLES:
            for scale in TTA_SCALES:
                x = np.stack([preprocess(im, False, angle=angle, scale=scale) for im in imgs])
                if n < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.uint8)])
                out = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30)
                acc += to_fractions(out).sum(0)
                n_views += 8
        return np.clip(acc / n_views, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
