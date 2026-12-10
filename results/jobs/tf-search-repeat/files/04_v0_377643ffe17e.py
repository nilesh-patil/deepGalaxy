"""Dirichlet-multinomial on vote counts: one change against rung 0 (patch_sigmoid), namely how the answer is
posed and trained.

Everything up to the last layer is rung 0:
  * the central 256 px at half resolution (128 px)
  * an 8 x 8 grid of 16 px patches, linear patch embedding, learned positions
  * 6 pre-norm blocks of width 192
  * the mean over the 64 tokens
  * AdamW 0.05, warm-up to 5e-4 over 5% then a cosine to zero, batch 128, float32, no augmentation

The answer: the 30 outputs are read as Dirichlet concentrations, alpha = 1 + 99 * sigmoid(z), one per
answer, grouped by question. The training target is the vote COUNTS, not the fractions: votes for an
answer = round(fraction * votes of its question). Per question the loss is the negative log-likelihood
of those counts under a Dirichlet-multinomial with concentrations alpha (the terms that do not depend on
alpha are dropped), summed over the 10 questions and averaged over the batch.

Why this framing: a question with no votes contributes exactly zero. A question with 2 or 4 votes
(bulge-shape, the spiral questions) pulls weakly, as its fraction is mostly noise. A question with 40
votes pulls hard. The over-dispersion of the Dirichlet absorbs the spread between volunteers.

Output rule: the predicted fraction of an answer is alpha_i / sum of alpha over its question, the mean
of the Dirichlet.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "answer posed as vote counts: 30 Dirichlet concentrations (1..100) grouped by question, Dirichlet-multinomial NLL of the vote counts, fractions = alpha / sum alpha"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "per question Dirichlet-multinomial negative log-likelihood of the vote counts (alpha = 1 + 99 sigmoid), summed over questions, mean over galaxies; unasked questions add zero"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255) cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 Dirichlet concentrations read from the mean of the 64 output tokens, one Dirichlet per question; trained on vote counts with a Dirichlet-multinomial likelihood"
OUTPUT_RULE = "per question, fraction of an answer = alpha_i / sum of alpha over the question's answers (the Dirichlet mean)"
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
ALPHA_SPAN = 99.0      # alpha in 1..100


def view(img):
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    return (np.stack([view(_SPLIT.image(int(i))) for i in rows]),
            _SPLIT.targets[rows], _SPLIT.votes[rows])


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


def build_encoder(n_outputs, output_activation):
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
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, padding="valid", name="patch_projection")(x)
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
    out = layers.Dense(n_outputs, activation=output_activation, name="answers")(x)
    return keras.Model(image, out, name="patch_encoder")


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


def answer_question_index(groups):
    idx = np.zeros(groups[-1][1], dtype=np.int64)
    for q, (lo, hi) in enumerate(groups):
        idx[lo:hi] = q
    return idx


def to_counts(targets, votes, answer_q):
    """Votes per answer: round(fraction * votes of its question); 0 where the question was not asked."""
    frac = np.nan_to_num(targets.astype(np.float64), nan=0.0)
    n = votes[:, answer_q].astype(np.float64)
    return np.rint(frac * n).astype(np.float32)


def dirichlet_multinomial_nll(groups):
    def loss(counts, z):
        import jax.numpy as jnp
        from jax.scipy.special import gammaln

        z = jnp.asarray(z, jnp.float32)
        k = jnp.asarray(counts, jnp.float32)
        alpha = ALPHA_MIN + ALPHA_SPAN * (1.0 / (1.0 + jnp.exp(-z)))
        total = jnp.zeros(z.shape[0], jnp.float32)
        for lo, hi in groups:
            kq = k[:, lo:hi]
            aq = alpha[:, lo:hi]
            n = jnp.sum(kq, axis=-1)
            a = jnp.sum(aq, axis=-1)
            ll = gammaln(a) - gammaln(n + a) + jnp.sum(gammaln(kq + aq) - gammaln(aq), axis=-1)
            total = total - ll
        return jnp.mean(total)

    return loss


def dirichlet_mean(z, groups):
    z = z.astype(np.float64)
    alpha = ALPHA_MIN + ALPHA_SPAN / (1.0 + np.exp(-z))
    out = np.zeros_like(alpha)
    for lo, hi in groups:
        out[:, lo:hi] = alpha[:, lo:hi] / alpha[:, lo:hi].sum(axis=1, keepdims=True)
    return out


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))
    groups = question_groups(ctx.questions)
    answer_q = answer_question_index(groups)
    model = build_encoder(30, None)   # 30 raw outputs; alpha = 1 + 99 sigmoid is applied in the loss and in predict()
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=dirichlet_multinomial_nll(groups))
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        x, t, v = next(feed)
        y = to_counts(t, v, answer_q)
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
        return dirichlet_mean(np.asarray(model.predict_on_batch(x))[:n], groups)

    return {"predict": predict, "model": model}
