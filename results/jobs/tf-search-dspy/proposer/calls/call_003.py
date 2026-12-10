"""The best file so far (rung 0 with dihedral augmentation) with one change: the answer is posed as Dirichlet
concentrations fitted to the vote COUNTS by a Dirichlet-multinomial likelihood.

Everything about the sequence, the network, the augmentation and the recipe is candidate 77cfa9d4bbec. The
model sees the central 256 px of the image at half resolution (128 px). Each training view gets a random
rotation by a multiple of 90 degrees and a random mirror flip. The view is cut into an 8 x 8 grid of 16 px
patches. The model has a linear patch embedding, learned positions, and 6 pre-norm encoder blocks of width 192
(3 heads, MLP 768). The output is read from the mean over the 64 output tokens. Training uses AdamW (weight
decay 0.05) with batch 128, a warm-up to 5e-4 over the first 5% of the budget, then a cosine to zero, in
float32. At test the prediction is the mean over the 8 dihedral views.

What changes is how the answer is posed and trained. A vote fraction for a deep question such as bulge-shape
rests on a median of 2 votes, and for spiral-winding on 4. Under MSE, a 1-of-2 split counts as a target of
exactly 0.5, with the same weight as a 43-vote first question. The model spends much of its effort chasing
that noise. Here each of the 30 outputs is a Dirichlet concentration, alpha = 1 + 99 * sigmoid(z). Per
question the loss is the negative log-likelihood of the observed vote counts under a Dirichlet-multinomial
with those concentrations. The counts are k = round(fraction * votes of the question). The terms that do not
depend on alpha are dropped:
    -[lgamma(A) - lgamma(N + A) + sum_i (lgamma(k_i + alpha_i) - lgamma(alpha_i))],   A = sum_i alpha_i
The loss is summed over the 10 questions and averaged over the batch. An unasked question has N = 0 and
adds exactly nothing. A question with few votes constrains the expected fractions only weakly, so the
model must fall back on what it learns from well-measured galaxies. That gives the shrinkage towards a
sensible mean which minimises squared error on noisy targets.

The answer: per question the expected vote fractions alpha_i / A. These sum to one inside each question.
They are averaged over the 8 dihedral views.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "best file (dihedral aug) with the answer posed as Dirichlet concentrations per question, trained by the Dirichlet-multinomial likelihood of the vote counts instead of MSE on fractions"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts per question (alpha = 1 + 99 sigmoid), summed over questions, mean over the batch; unasked questions add nothing"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly rotated by a multiple of 90 deg and mirrored in training, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 Dirichlet concentrations (1 + 99 sigmoid) read from the mean of the 64 output tokens, 10 groups, one per question; Dirichlet-multinomial likelihood of the vote counts"
OUTPUT_RULE = "per question alpha_i / sum(alpha) of its answers gives the vote fractions, averaged over the 8 dihedral views (4 rotations x flip)"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128             # side of the centre view the network sees, in half-resolution pixels
PATCH = 16
GRID = VIEW // PATCH   # 8 patches a side
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05          # share of the time budget spent on the linear warm-up
PREDICT_BATCH = 64     # images per prediction call; 8 views each go through the network at once
N_VIEWS = 8
WORKERS = 7            # loader processes
ALPHA_MIN = 1.0
ALPHA_SPAN = 99.0


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))    # 2x2 block average: 212 px
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(v, k):
    """Element k (0..7) of the dihedral group of the square applied to an (H, W, C) array."""
    v = np.rot90(v, k % 4, axes=(0, 1))
    if k >= 4:
        v = v[:, ::-1]
    return v


def question_groups(questions):
    """(first, one past last) output index of every question, in the order of the 30 outputs."""
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


def answer_question_index(groups):
    """For each of the 30 answers, the index of its question (column of .votes)."""
    idx = np.zeros(groups[-1][1], np.int64)
    for q, (lo, hi) in enumerate(groups):
        idx[lo:hi] = q
    return idx


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None
_RNG = None
_QIDX = None


def _init_worker(split, qidx):
    global _SPLIT, _RNG, _QIDX
    _SPLIT = split
    _QIDX = qidx
    _RNG = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))


def _load_batch(rows):
    ks = _RNG.integers(0, N_VIEWS, size=len(rows))
    x = np.stack([dihedral(view(_SPLIT.image(int(i))), int(k)) for i, k in zip(rows, ks)])
    frac = np.nan_to_num(_SPLIT.targets[rows], nan=0.0)
    votes = np.asarray(_SPLIT.votes[rows], np.float32)[:, _QIDX]
    counts = np.round(frac * votes).astype(np.float32)   # votes per answer; 0 everywhere for an unasked question
    return x, counts


def batches(pool, n_rows, ahead=24):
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
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)   # a linear map of every 16x16x3 patch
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
    x = layers.GlobalAveragePooling1D()(x)   # the mean over the 64 output tokens
    out = layers.Dense(n_outputs, activation=output_activation, name="answers")(x)
    return keras.Model(image, out, name="patch_encoder")


def dirichlet_multinomial_loss(groups):
    """Negative log-likelihood of the vote counts, alpha-independent terms dropped; mean over the batch."""

    def loss(counts, s):
        from jax.scipy.special import gammaln
        from keras import ops

        alpha = ALPHA_MIN + ALPHA_SPAN * s          # s is the sigmoid output, 0..1
        total = 0.0
        for lo, hi in groups:
            k = counts[:, lo:hi]
            a = alpha[:, lo:hi]
            n = ops.sum(k, axis=-1)
            big_a = ops.sum(a, axis=-1)
            ll = (gammaln(big_a) - gammaln(n + big_a)
                  + ops.sum(gammaln(k + a) - gammaln(a), axis=-1))   # exactly 0 when n == 0
            total = total - ll
        return ops.mean(total)

    return loss


def fractions_from_sigmoid(s, groups):
    alpha = ALPHA_MIN + ALPHA_SPAN * s.astype(np.float64)
    out = np.zeros_like(alpha)
    for lo, hi in groups:
        out[..., lo:hi] = alpha[..., lo:hi] / alpha[..., lo:hi].sum(axis=-1, keepdims=True)
    return out


def rate(done):
    """Learning rate after the share ``done`` of the time budget: linear warm-up, then a cosine to zero."""
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    groups = question_groups(ctx.questions)
    qidx = answer_question_index(groups)
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, qidx))
    feed = batches(pool, len(split))
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=dirichlet_multinomial_loss(groups))
    stop_before = 15 if ctx.train_seconds >= 300 else 5   # seconds kept back so that train() returns in time
    while ctx.time_left() > stop_before:
        x, y = next(feed)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        base = [view(im) for im in images]
        n = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - n)   # one fixed shape, so the prediction step is compiled once
        # layout: view k of image i at row k * PREDICT_BATCH + i
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.float32)
        s = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        frac = fractions_from_sigmoid(s, groups).reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(frac[:n], 0.0, 1.0)

    return {"predict": predict, "model": model}
