"""Rung: the vote-count loss of the galaxy-morphology literature on top of the best convnet so far.

One named step from 467285e2dfe6 (ImageNet-pretrained EfficientNetV2B0 at 160 px, masked MSE,
RMSE 0.1799): the training loss changes. Nothing else does: same backbone, input size,
loader, augmentations, optimiser, schedule and test-time augmentation.

The loss follows arXiv:2102.08414. Each of the 30 outputs is a Dirichlet concentration alpha in
1..100 (1 + 99 * sigmoid). For each question the loss is the negative log-likelihood of the
observed vote COUNTS k (N = their sum) under a Dirichlet-multinomial:
    log p(k | alpha, N) = const + lgamma(A) - lgamma(N + A) + sum_i [lgamma(k_i + alpha_i) - lgamma(alpha_i)]
with A = sum of the question's alphas. The loss is summed over questions and averaged over the batch.
Votes for an answer = round(fraction * votes of its question). An unasked question has N = 0, so it
adds exactly zero to the loss and gradient (the masking comes from the likelihood itself), and
questions with few votes weigh less than well-measured ones.
Predicted fraction: alpha_i / A within each question; the 8 flips / quarter-turns are averaged
in fraction space.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "best EfficientNetV2B0 160 px rung with the MSE swapped for the Dirichlet-multinomial likelihood of the vote counts (per-question, unasked questions drop out)"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: EfficientNetV2B0 (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (alpha = 1 + 99 sigmoid)"

BATCH = 64
PEAK_LR = 4e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
CROP_FRAC = 0.83
SHIFT_FRAC = 0.03
SCALE_JITTER = 0.06
WORKERS = 7
STOP_MARGIN = 45
ALPHA_MIN = 1.0
ALPHA_SPAN = 99.0
INIT_CONC = 30.0        # initial alphas are about 1 + INIT_CONC * mean fraction of the answer


def preprocess(img, train, rng=None):
    """PIL image -> (INPUT_PX, INPUT_PX, 3) uint8."""
    try:
        img.draft("RGB", (212, 212))
    except Exception:
        pass
    if img.mode != "RGB":
        img = img.convert("RGB")
    from PIL import Image

    s = img.size[0]
    side = CROP_FRAC * s
    cx = cy = s / 2.0
    if train:
        img = img.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    half = side / 2.0
    box = (cx - half, cy - half, cx + half, cy + half)
    img = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=box)
    x = np.asarray(img, dtype=np.uint8)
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


def question_index(questions):
    """Index of the question of each of the 30 outputs, in output order."""
    qidx = []
    for qi, (_, answers) in enumerate(questions.items()):
        qidx.extend([qi] * len(answers))
    return np.asarray(qidx, np.int64)


def vote_counts(targets, votes, qidx):
    """(N, 30) vote counts per answer; 0 where the question was not asked."""
    t = np.asarray(targets, np.float64)
    v = np.asarray(votes, np.float64)[:, qidx]
    ok = np.isfinite(t)
    k = np.where(ok, np.rint(np.where(ok, t, 0.0) * v), 0.0)
    return np.maximum(k, 0.0).astype(np.float32)


def make_loss(qmat):
    """Dirichlet-multinomial NLL of the counts; qmat (30, n_questions) one-hot."""
    import jax.numpy as jnp
    from jax.scipy.special import gammaln

    q = jnp.asarray(qmat, jnp.float32)

    def dm_nll(k, y_pred):
        k = jnp.asarray(k, jnp.float32)
        alpha = ALPHA_MIN + ALPHA_SPAN * jnp.asarray(y_pred, jnp.float32)
        n_q = k @ q
        a_q = alpha @ q
        ll = jnp.sum(gammaln(a_q) - gammaln(n_q + a_q), axis=-1) \
            + jnp.sum(gammaln(k + alpha) - gammaln(alpha), axis=-1)
        return -jnp.mean(ll)

    return dm_nll


def build_model(answer_means):
    import keras

    backbone = keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.Dropout(0.2)(x)
    a0 = INIT_CONC * np.asarray(answer_means, np.float64)
    p = np.clip(a0 / ALPHA_SPAN, 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="effnetv2b0_dirichlet")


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

    qidx = question_index(ctx.questions)
    assert len(qidx) == 30
    n_q = int(qidx.max()) + 1
    qmat = np.zeros((30, n_q), np.float32)
    qmat[np.arange(30), qidx] = 1.0
    counts = vote_counts(split.targets, split.votes, qidx)

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    model.compile(optimizer=opt, loss=make_loss(qmat))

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
        s = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
        alpha = ALPHA_MIN + ALPHA_SPAN * s
        total = (alpha @ qmat.astype(np.float64))[:, qidx]
        fr = (alpha / total).reshape(8, BATCH, 30).mean(0)
        return np.clip(fr, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
