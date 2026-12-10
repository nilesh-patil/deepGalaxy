"""Formulation search: rung 0 with the answer posed as Dirichlet concentrations fitted to vote COUNTS.

The image and sequence are exactly those of rung 0: the 424 px jpeg decoded in full, 2x2 block average
(212 px), the central 128 px kept, cut into an 8 x 8 grid of 16 px patches, linear patch projection,
learned positions, 6 pre-norm blocks of width 192 (3 heads, MLP 768), final layer norm, mean over tokens.

What changes is the answer (arXiv:2102.08414). The 30 outputs are Dirichlet concentrations,
alpha = 1 + 99 * sigmoid(z), one per answer. For every question the loss is the negative log-likelihood
of the observed vote counts k (k_i = round(fraction_i * votes of the question), N = sum k_i) under a
Dirichlet-multinomial with those concentrations, summed over the 10 questions and averaged over the batch.
Terms that do not depend on alpha are dropped:
    -[ lgamma(A) - lgamma(N + A) + sum_i (lgamma(k_i + alpha_i) - lgamma(alpha_i)) ],   A = sum alpha_i
A question with no votes (N = 0) contributes exactly zero; a question with few votes constrains alpha only
weakly, so the noisy deep questions are weighed by how much evidence they carry. The predicted vote
fraction of an answer is the Dirichlet mean alpha_i / A within its question.

The recipe: as rung 0 (AdamW, weight decay 0.05, batch 128, warm-up to 5e-4 over 5% of the budget, cosine
to zero, float32, no augmentation, 7 loader processes).
"""

import multiprocessing
from collections import deque

import numpy as np

IDEA = "rung 0 network and sequence, answer posed as per-question Dirichlet concentrations (1..100) trained with the Dirichlet-multinomial NLL of the vote counts; fraction = alpha_i / A"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over the 10 questions (unasked questions add zero), mean over the batch"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255) cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 outputs read from the mean of the 64 output tokens, squashed to Dirichlet concentrations alpha = 1 + 99*sigmoid; per question Dirichlet-multinomial likelihood of the vote counts"
OUTPUT_RULE = "per question the predicted fractions are alpha_i / sum of the question's alphas (the Dirichlet mean)"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
WORKERS = 7
ALPHA_MIN = 1.0
ALPHA_SPAN = 99.0


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


# --- loader processes ---
_SPLIT = None
_QIDX = None   # question index of each of the 30 answers


def _init_worker(split, qidx):
    global _SPLIT, _QIDX
    _SPLIT = split
    _QIDX = np.asarray(qidx, dtype=np.int64)


def _load_batch(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    frac = _SPLIT.targets[rows]                                   # (B, 30), NaN where unasked
    votes = np.asarray(_SPLIT.votes[rows], dtype=np.float32)      # (B, 10)
    per_answer = votes[:, _QIDX]                                  # (B, 30)
    ok = np.isfinite(frac)
    counts = np.where(ok, np.rint(np.where(ok, frac, 0.0) * per_answer), 0.0)
    return x, np.maximum(counts, 0.0).astype(np.float32)


def batches(pool, n_rows, ahead=24):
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


def build_encoder(n_outputs):
    import keras
    from keras import layers

    class AddPositions(layers.Layer):
        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((VIEW, VIEW, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)
    x = layers.Reshape((GRID * GRID, WIDTH))(x)
    x = AddPositions(name="positions")(x)
    for _ in range(DEPTH):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.MultiHeadAttention(num_heads=HEADS, key_dim=WIDTH // HEADS)(h, h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dense(MLP_UNITS, activation="gelu")(h)
        h = layers.Dense(WIDTH)(h)
        x = layers.Add()([x, h])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(n_outputs, activation="sigmoid", name="answers")(x)   # squashed to alpha in the loss
    return keras.Model(image, out, name="patch_encoder_dirichlet")


def make_loss(qmat):
    """Dirichlet-multinomial NLL of vote counts; qmat (30, 10) maps answers to questions."""
    import jax.numpy as jnp
    from jax.scipy.special import gammaln

    q = jnp.asarray(qmat, dtype=jnp.float32)

    def dirichlet_multinomial(y_true, y_pred):
        k = jnp.asarray(y_true, jnp.float32)                       # (B, 30) vote counts
        alpha = ALPHA_MIN + ALPHA_SPAN * jnp.asarray(y_pred, jnp.float32)
        big_a = alpha @ q                                          # (B, 10)
        big_n = k @ q                                              # (B, 10)
        per_question = gammaln(big_a) - gammaln(big_n + big_a)
        per_answer = gammaln(k + alpha) - gammaln(alpha)           # zero where k = 0
        log_lik = jnp.sum(per_question, axis=-1) + jnp.sum(per_answer, axis=-1)
        return -jnp.mean(log_lik)

    return dirichlet_multinomial


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    sizes = [len(list(answers)) for answers in ctx.questions.values()]
    qidx = np.concatenate([np.full(n, j, dtype=np.int64) for j, n in enumerate(sizes)])
    n_out = int(qidx.size)
    qmat = np.zeros((n_out, len(sizes)), np.float32)
    qmat[np.arange(n_out), qidx] = 1.0

    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker,
                                                     initargs=(split, qidx.tolist()))
    feed = batches(pool, len(split))
    model = build_encoder(n_out)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=make_loss(qmat))
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        x, y = next(feed)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.float32)
        n = len(x)
        if n < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
        s = np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n]
        alpha = ALPHA_MIN + ALPHA_SPAN * s
        total = (alpha @ qmat.astype(np.float64))[:, qidx]       # each answer's question total
        return np.clip(alpha / total, 0.0, 1.0)

    return {"predict": predict, "model": model}
