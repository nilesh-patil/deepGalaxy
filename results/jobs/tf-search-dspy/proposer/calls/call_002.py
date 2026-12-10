"""Dirichlet-multinomial variant of rung 0: the same sequence, network and recipe, but the answer is posed as
Dirichlet concentrations trained on the vote COUNTS rather than as fractions trained with MSE.

The image and the sequence are those of rung 0: the 424 px jpeg is averaged over 2x2 blocks (212 px), the
central 128 px are kept and cut into an 8x8 grid of 16 px patches. A linear patch projection and learned
positions give 64 tokens. The network has 6 pre-norm blocks of width 192 (3 heads, MLP 768), a final layer
norm and the mean over the tokens.

The answer: 30 sigmoid outputs s, one per answer, become Dirichlet concentrations alpha = 1 + 99 s. For each
question the loss is the negative log-likelihood of the observed vote counts k (N = sum k) under a
Dirichlet-multinomial with those concentrations:
    -[lgamma(A) - lgamma(N + A) + sum_i (lgamma(k_i + alpha_i) - lgamma(alpha_i))],  A = sum alpha_i
summed over the 10 questions. The terms that do not depend on alpha are left out. An unasked question has
N = 0 and contributes exactly zero, and a question with few votes contributes little. The counts are
round(fraction * votes of the question).

The prediction is the mean of the Dirichlet: alpha_i / A of the answer's question.

The recipe is that of rung 0: AdamW (weight decay 0.05), batch 128, linear warm-up to 5e-4 over 5% of the
budget and then a cosine to zero, float32, no augmentation, 7 loader processes.
"""

import multiprocessing
from collections import deque

import numpy as np

IDEA = "rung 0 with the answer posed as per-question Dirichlet concentrations (1..100) trained by Dirichlet-multinomial NLL on vote counts; prediction alpha/A"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over the 10 questions (unasked questions contribute zero)"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255) cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 sigmoid outputs from the mean of the 64 output tokens mapped to Dirichlet concentrations alpha = 1 + 99*s; per-question Dirichlet-multinomial NLL on vote counts"
OUTPUT_RULE = "fraction of answer i = alpha_i / sum of alpha over the answers of its question (Dirichlet mean)"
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


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    return np.stack([view(_SPLIT.image(int(i))) for i in rows]), rows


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
    out = layers.Dense(n_outputs, activation="sigmoid", name="answers")(x)
    return keras.Model(image, out, name="patch_encoder_dirichlet")


def question_matrix(questions):
    """(30, 10) one-hot matrix: answer -> its question, in the order of the 30 outputs."""
    sizes = [len(answers) for answers in questions.values()]
    m = np.zeros((sum(sizes), len(sizes)), np.float32)
    a = 0
    for q, n in enumerate(sizes):
        m[a:a + n, q] = 1.0
        a += n
    return m


def make_loss(S):
    from keras import ops
    from jax.scipy.special import gammaln

    S_const = np.asarray(S, np.float32)

    def dirichlet_multinomial_nll(y_true, y_pred):
        k = ops.cast(y_true, "float32")                           # vote counts per answer (0 where unasked)
        alpha = ALPHA_MIN + ALPHA_SPAN * ops.cast(y_pred, "float32")
        A = ops.matmul(alpha, S_const)                            # (B, 10) total concentration per question
        N = ops.matmul(k, S_const)                                # (B, 10) votes per question
        per_answer = gammaln(k + alpha) - gammaln(alpha)
        per_question = gammaln(A) - gammaln(N + A)
        loglik = ops.sum(per_answer, axis=-1) + ops.sum(per_question, axis=-1)
        return -ops.mean(loglik)

    return dirichlet_multinomial_nll


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    S = question_matrix(ctx.questions)
    q_of_answer = S.argmax(axis=1)

    fractions = np.nan_to_num(np.asarray(split.targets, np.float32), nan=0.0)
    votes = np.asarray(split.votes, np.float32)
    counts = np.round(fractions * votes[:, q_of_answer]).astype(np.float32)   # (N, 30)

    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))
    model = build_encoder(S.shape[0])
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=make_loss(S))
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        x, rows = next(feed)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), counts[rows], return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.float32)
        n = len(x)
        if n < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
        s = np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n]
        alpha = ALPHA_MIN + ALPHA_SPAN * s
        total = (alpha @ S.astype(np.float64))[:, q_of_answer]
        return np.clip(alpha / total, 0.0, 1.0)

    return {"predict": predict, "model": model}
