"""Rung: the multinomial likelihood of the vote counts with per-question softmax outputs.

This is one named step from the best rung so far (3069516940b1). The 2025 paper of this data
collection trains its baselines this way: the model predicts a probability for each answer of
each question, and the loss is the negative log-likelihood of the observed vote counts summed
over questions.

What changes:
  * Output. Before, there were 30 independent sigmoids. Now the 30 logits are split by question
    and each question gets a log-softmax, so the predicted fractions of a question sum to 1 by
    construction. That is the decision-tree structure of the labels built into the head.
  * Loss. Before, it was masked MSE on the fractions. Now it is
        -sum_q sum_i k_qi log p_qi / sum k,
    where the counts are k = round(fraction * votes of the question).
      - An unasked question has no votes, so it adds nothing to the loss or the gradient. No
        NaN mask is needed.
      - A question answered by few volunteers weighs less, because its fractions are noisier.
      - The per-galaxy minimiser is still the true answer probability, which is what the RMSE
        rewards.
    This is a different loss from the Dirichlet-multinomial tried on EfficientNetV2B0. There is
    no concentration parameter here, and the outputs are a true softmax rather than
    alpha / sum(alpha).
  * The bias of each question's logits starts at log of the mean training fraction,
    renormalised per question.

What stays as in the best rung: the ConvNeXtTiny ImageNet backbone at 160 px, the tight
full-resolution central crop loader with rotations and flips, AdamW with the wall-clock cosine
schedule, and the 8-view dihedral test-time average (done on probabilities).
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "per-question softmax outputs trained on the multinomial likelihood of the vote counts (2025 paper's loss) instead of sigmoids with masked MSE, on the best ConvNeXtTiny 160 px tight-crop rung"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "multinomial negative log-likelihood of the vote counts with a softmax per question, summed over questions, normalised by total votes in the batch"

BATCH = 64
PEAK_LR = 1.5e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.50        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.02       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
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


def vote_counts(split, sizes):
    """(N, 30) float32 vote counts per answer; 0 where the question was not asked."""
    qidx = np.repeat(np.arange(len(sizes)), sizes)
    votes = np.asarray(split.votes, np.float64)[:, qidx]
    frac = np.nan_to_num(np.asarray(split.targets, np.float64), nan=0.0)
    k = np.rint(np.clip(frac, 0.0, 1.0) * votes)
    k[~np.isfinite(k)] = 0.0
    return k.astype(np.float32)


def multinomial_nll(k, logp):
    from keras import ops

    k = ops.cast(k, "float32")
    logp = ops.cast(logp, "float32")
    return -ops.sum(k * logp) / ops.maximum(ops.sum(k), 1.0)


def build_model(answer_means, sizes):
    import keras
    from keras import ops

    class QuestionLogSoftmax(keras.layers.Layer):
        """30 logits -> log-probabilities, softmax taken separately within each question."""

        def __init__(self, sizes, **kwargs):
            super().__init__(**kwargs)
            self.sizes = [int(s) for s in sizes]

        def call(self, z):
            z = ops.cast(z, "float32")
            outs, lo = [], 0
            for s in self.sizes:
                outs.append(ops.log_softmax(z[:, lo:lo + s], axis=-1))
                lo += s
            return ops.concatenate(outs, axis=-1)

        def get_config(self):
            cfg = super().get_config()
            cfg["sizes"] = self.sizes
            return cfg

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)

    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, None)
    bias, lo = np.zeros(30, np.float64), 0
    for s in sizes:
        q = p[lo:lo + s] / p[lo:lo + s].sum()
        bias[lo:lo + s] = np.log(q)
        lo += s
    z = keras.layers.Dense(30, dtype="float32", name="answer_logits",
                           bias_initializer=keras.initializers.Constant(bias.astype(np.float32)))(x)
    out = QuestionLogSoftmax(sizes, dtype="float32", name="question_log_softmax")(z)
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

    sizes = [len(list(a)) for a in ctx.questions.values()]
    assert sum(sizes) == 30, sizes
    counts = vote_counts(split, sizes)

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means, sizes)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=multinomial_nll)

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
        logp = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
        p = np.exp(logp).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
