"""Rung: the vote-count loss of the morphology literature on top of the best backbone so far.

One named step from 467285e2dfe6 (ImageNet-pretrained EfficientNetV2B0 at 160 px, fast PIL
draft-mode loader, masked MSE on vote fractions): the loss changes, nothing else does.

Loss (arXiv:2102.08414): the network gives one output per answer, squashed to a Dirichlet
concentration alpha in 1..100. Per question, the negative log-likelihood of the vote COUNTS k
(N = their sum) under a Dirichlet-multinomial:
   log p(k | alpha, N) = lgamma(N+1) - sum lgamma(k_i+1) + lgamma(A) - lgamma(N+A)
                         + sum [lgamma(k_i+alpha_i) - lgamma(alpha_i)],   A = sum alpha_i
summed over the 10 questions and averaged over the batch. An unasked question (N = 0) adds exactly
zero to the loss and the gradient, and a question answered by few volunteers weighs less than one
answered by many. Counts: k = round(fraction * votes of the question), as the task defines them.
The predicted fraction of an answer is alpha_i / A of its question.

The output biases start so that alpha_i / A equals the training mean of each answer (with every
alpha above 1), so the first steps start from the mean predictor as the previous rung did.

Everything else is the previous rung: AdamW (weight decay 0.05), batch 64, mixed_float16 with a
float32 output layer, warm-up and a wall-clock cosine decay to zero, full rotations, flips and crop
jitter in the loaders, and prediction as the mean of the 8 flips/quarter-turns (of the fractions).
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "the EfficientNetV2B0 160 px rung with its masked MSE replaced by a Dirichlet-multinomial likelihood of the vote counts (alpha in 1..100, prediction alpha/A)"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: EfficientNetV2B0 (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add nothing)"

BATCH = 64
PEAK_LR = 4e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
CROP_FRAC = 0.83        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.03       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
WORKERS = 7
STOP_MARGIN = 45        # seconds kept for compiling the prediction step and returning
ALPHA_MIN = 1.0
ALPHA_SPAN = 99.0       # alpha = ALPHA_MIN + ALPHA_SPAN * sigmoid(z)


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


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, np.asarray(rows)


def batches(pool, n_rows, ahead=32):
    """Shuffled batches for ever, with at most ``ahead`` of them being prepared at any time."""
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
    """Question number of each of the 30 outputs, in output order."""
    qidx = []
    for qi, (_, answers) in enumerate(questions.items()):
        qidx.extend([qi] * len(answers))
    qidx = np.asarray(qidx, np.int64)
    assert len(qidx) == 30, len(qidx)
    return qidx


def vote_counts(targets, votes, qidx):
    """(N, 30) vote counts: round(fraction * votes of the question); 0 where the question was not asked."""
    f = np.nan_to_num(np.asarray(targets, np.float64), nan=0.0)
    v = np.asarray(votes, np.float64)[:, qidx]
    return np.rint(f * v).astype(np.float32)


def make_dirichlet_multinomial_loss(qidx):
    member = np.zeros((30, int(qidx.max()) + 1), np.float32)
    member[np.arange(30), qidx] = 1.0

    def loss(k, alpha):
        import jax.numpy as jnp
        from jax.scipy.special import gammaln

        k = jnp.asarray(k, jnp.float32)
        alpha = jnp.asarray(alpha, jnp.float32)
        m = jnp.asarray(member)
        n_q = k @ m              # (n, 10) votes per question
        a_q = alpha @ m          # (n, 10) total concentration per question
        log_p = (jnp.sum(gammaln(n_q + 1.0) + gammaln(a_q) - gammaln(n_q + a_q), axis=1)
                 + jnp.sum(gammaln(k + alpha) - gammaln(alpha) - gammaln(k + 1.0), axis=1))
        return -jnp.mean(log_p)

    return loss


def initial_bias(answer_means, qidx):
    """Biases with alpha_i / A = mean answer fraction and every alpha a little above its minimum."""
    means = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1.0)
    alpha = np.zeros(30)
    for q in np.unique(qidx):
        sel = qidx == q
        mq = means[sel] / means[sel].sum()
        c = 1.2 / mq.min()
        c = min(c, 90.0 / mq.max())  # keep every alpha well inside 1..100
        alpha[sel] = np.clip(c * mq, ALPHA_MIN + 0.05, ALPHA_MIN + ALPHA_SPAN - 1.0)
    s = (alpha - ALPHA_MIN) / ALPHA_SPAN
    return np.log(s / (1 - s)).astype(np.float32)


def build_model(bias):
    import keras

    backbone = keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.Dropout(0.2)(x)
    z = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                           bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    alpha = keras.layers.Rescaling(ALPHA_SPAN, offset=ALPHA_MIN, dtype="float32", name="alpha")(z)
    return keras.Model(inp, alpha, name="effnetv2b0_dirichlet")


def _dihedral(x):
    """(n, h, w, c) -> (8n, h, w, c): the 8 flips / quarter turns of a square image."""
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
    counts = vote_counts(split.targets, split.votes, qidx)
    member = np.zeros((30, int(qidx.max()) + 1), np.float64)
    member[np.arange(30), qidx] = 1.0

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(initial_bias(ctx.answer_means, qidx))
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    model.compile(optimizer=opt, loss=make_dirichlet_multinomial_loss(qidx))

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, rows = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), counts[rows], return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        alpha = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64)
        total = (alpha @ member)[:, qidx]
        p = (alpha / total).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
