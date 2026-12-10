"""The best file (rung 0 with dihedral augmentation) with ONE change: how the answer is posed and trained.

The sequence, the network, the augmentation, the recipe and the test-time mean over the 8 dihedral views are
those of candidate 77cfa9d4bbec. The central 256 px of the image are taken at half resolution (128 px). That
view is cut into an 8 x 8 grid of 16 px patches with a linear patch embedding and learned positions. The
network is 6 pre-norm blocks of width 192 with a mean over the 64 output tokens. Training uses AdamW, batch
128, warm-up and cosine by time, float32.

What changes: the targets are vote fractions built on very different numbers of votes. Smooth-or-featured
rests on about 43 votes, bulge-shape on 2 and the spiral questions on 4. Masked MSE treats a fraction from
2 votes as being as certain as one from 43, so the network spends effort fitting noise in the deep
questions. Here each of the 30 outputs is a Dirichlet concentration alpha = 1 + 99 * sigmoid(z). The loss is
the Dirichlet-multinomial negative log-likelihood of the vote COUNTS of every question, summed over
questions and averaged over the batch. Count = round(fraction * votes of the question). An unasked question
(0 votes) adds exactly zero; a question with few votes adds a flat likelihood and so a small gradient.

Predicted vote fractions: alpha_i / sum of alpha over the answers of its question, which is the expected
fraction under the model's Dirichlet. These sum to one inside every question. Averaged over the 8 dihedral
views at test.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "the best file with the answer posed as Dirichlet concentrations per answer, trained with the Dirichlet-multinomial likelihood of the vote counts (few-vote questions weigh less)"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts of every question (alpha = 1 + 99 sigmoid), summed over questions, mean over the batch; unasked questions add zero"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly rotated by a multiple of 90 deg and mirrored in training, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 Dirichlet concentrations (1 + 99 sigmoid of 30 outputs read from the mean of the 64 output tokens), one Dirichlet per question; Dirichlet-multinomial likelihood of the vote counts"
OUTPUT_RULE = "per question alpha_i / sum of its alphas (the expected vote fraction under the Dirichlet), averaged over the 8 dihedral views of the image"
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
N_VIEWS = 8
WORKERS = 7
ALPHA_MIN = 1.0
ALPHA_SPAN = 99.0


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(v, k):
    """Element k (0..7) of the dihedral group of the square applied to an (H, W, C) array."""
    v = np.rot90(v, k % 4, axes=(0, 1))
    if k >= 4:
        v = v[:, ::-1]
    return v


_SPLIT = None
_RNG = None


def _init_worker(split):
    global _SPLIT, _RNG
    _SPLIT = split
    _RNG = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))


def _load_batch(rows):
    ks = _RNG.integers(0, N_VIEWS, size=len(rows))
    x = np.stack([dihedral(view(_SPLIT.image(int(i))), int(k)) for i, k in zip(rows, ks)])
    return x, _SPLIT.targets[rows], _SPLIT.votes[rows]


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
        """One learned vector per position of the sequence, added to the tokens."""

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
    out = layers.Dense(n_outputs, activation=output_activation, name="answers")(x)
    return keras.Model(image, out, name="patch_encoder")


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


def dirichlet_multinomial_nll(groups):
    """Negative log-likelihood of the vote counts; the terms that do not depend on alpha are left out."""

    def loss(counts, logits):
        from keras import ops
        from jax.scipy.special import gammaln

        counts = ops.cast(counts, "float32")
        alpha = ALPHA_MIN + ALPHA_SPAN * ops.sigmoid(logits)
        ll = ops.sum(gammaln(counts + alpha) - gammaln(alpha), axis=-1)
        for lo, hi in groups:
            a_sum = ops.sum(alpha[:, lo:hi], axis=-1)
            n_sum = ops.sum(counts[:, lo:hi], axis=-1)
            ll = ll + gammaln(a_sum) - gammaln(n_sum + a_sum)   # zero when the question has no votes
        return -ops.mean(ll)

    return loss


def fractions_from_logits(logits, groups):
    alpha = ALPHA_MIN + ALPHA_SPAN / (1.0 + np.exp(-logits.astype(np.float64)))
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
    groups = question_groups(ctx.questions)
    answer_question = np.concatenate([np.full(hi - lo, q) for q, (lo, hi) in enumerate(groups)])

    def counts_of(targets, votes):
        per_answer = votes[:, answer_question].astype(np.float32)
        return np.rint(np.nan_to_num(targets, nan=0.0) * per_answer).astype(np.float32)

    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))
    model = build_encoder(30, None)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=dirichlet_multinomial_nll(groups))
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        x, t, v = next(feed)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), counts_of(t, v), return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        base = [view(im) for im in images]
        n = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - n)
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.float32)
        logits = np.asarray(model.predict_on_batch(x))
        fr = fractions_from_logits(logits, groups).reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(fr[:n], 0.0, 1.0)

    return {"predict": predict, "model": model}
