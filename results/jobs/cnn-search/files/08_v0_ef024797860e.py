"""Rung: the multinomial loss on vote counts, from arXiv:2512.23691, on the best rung so far.

This makes one change to 3069516940b1 (ConvNeXtTiny, 160 px, tight 50 % crop decoded at full
resolution): the loss and the output layer.

  * Output: the network gives 30 logits. For each question, a softmax over its answers gives the
    predicted vote fractions, so a question's fractions always sum to 1. The best rung had 30
    independent sigmoids instead.
  * Loss: the negative log-likelihood of the vote COUNTS under a multinomial with those
    probabilities, summed over the 10 questions:
        -sum_q sum_i k_qi log p_qi   (the multinomial coefficient does not depend on the network)
    The count for an answer is round(fraction x votes of its question). An unasked question has
    no votes, so it adds nothing to the loss or the gradient. A question answered by many
    volunteers weighs more than one with a few noisy votes. The loss is divided by a fixed
    constant (the mean number of votes per training galaxy) so its size suits mixed precision.
  * Initialisation: each question's logits start at log(mean vote fraction), so the untrained
    network predicts the mean.

The Dirichlet-multinomial likelihood tied the MSE on EfficientNetV2B0 (0.1799 for both). That
loss used independent sigmoid-squashed concentrations. This one is the plain multinomial with a
softmax per question, as the 2025 baselines were trained. The loader, crop geometry, backbone,
AdamW with a wall-clock cosine schedule and the 8-view dihedral test-time average are unchanged.
The test-time average is taken over probabilities.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "per-question softmax outputs trained with the multinomial negative log-likelihood of the vote counts (2025 baseline loss) instead of masked MSE with sigmoids, on the best ConvNeXtTiny 160 px tight-crop rung"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "multinomial negative log-likelihood of the vote counts with a softmax per question, summed over questions (unasked questions have zero counts)"

BATCH = 64
PEAK_LR = 1.5e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.50
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 60


def preprocess(img, train, rng=None):
    """PIL image (decoded at full size) -> (INPUT_PX, INPUT_PX, 3) uint8."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s
    cx = cy = s / 2.0
    if train:
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        outer = int(math.ceil(side * 1.415)) + 4
        ox0 = int(round(cx - outer / 2.0))
        oy0 = int(round(cy - outer / 2.0))
        patch = img.crop((ox0, oy0, ox0 + outer, oy0 + outer))
        patch = patch.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
        pcx, pcy = cx - ox0, cy - oy0
        half = side / 2.0
        out = patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                           box=(pcx - half, pcy - half, pcx + half, pcy + half))
    else:
        half = side / 2.0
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


def question_groups(questions):
    """[(start, end)] column range of each question, and the question index of every answer."""
    groups, q_of = [], []
    start = 0
    for qi, answers in enumerate(questions.values()):
        n = len(answers)
        groups.append((start, start + n))
        q_of.extend([qi] * n)
        start += n
    return groups, np.asarray(q_of, np.int64)


def make_loss(groups, norm):
    def multinomial_nll(y_true, y_pred):
        from keras import ops

        logits = ops.cast(y_pred, "float32")
        logp = ops.concatenate([ops.log_softmax(logits[:, s:e], axis=-1) for s, e in groups], axis=-1)
        counts = ops.cast(y_true, "float32")
        n = ops.cast(ops.shape(counts)[0], "float32")
        return -ops.sum(counts * logp) / (n * norm)

    return multinomial_nll


def grouped_softmax(z, groups):
    out = np.empty_like(z)
    for s, e in groups:
        zz = z[:, s:e] - z[:, s:e].max(axis=1, keepdims=True)
        ez = np.exp(zz)
        out[:, s:e] = ez / ez.sum(axis=1, keepdims=True)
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
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1.0)
    bias = np.log(p).astype(np.float32)
    out = keras.layers.Dense(30, activation=None, dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answer_logits")(x)
    return keras.Model(inp, out, name="convnext_tiny_multinomial")


def _dihedral(x):
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        views.append(r)
        views.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(views, axis=0))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    groups, q_of = question_groups(ctx.questions)
    fractions = np.nan_to_num(np.asarray(split.targets, np.float32), nan=0.0)
    votes = np.asarray(split.votes, np.float32)
    counts = np.rint(fractions * votes[:, q_of]).astype(np.float32)
    norm = float(max(counts.sum(axis=1).mean(), 1.0))

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=make_loss(groups, norm))

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, rows = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), counts[rows], return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        z = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
        p = grouped_softmax(z, groups).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
