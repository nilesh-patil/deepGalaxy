"""One query token per question. One change against candidate e67a5bb3b9b8: how the answer is read out.

The sequence and the network are e67a5bb3b9b8:
  * log-polar resampling of the 128 px centre disc: 64 log-spaced radii x 128 angles
  * cut into 8 x 8 cells = 128 tokens, linear patch projection, learned positions
  * 6 pre-norm blocks of width 192, 3 heads, MLP 768

What changes is the read-out. The baseline averages all output tokens into one 192-vector and reads all 30
answers from it. The questions differ a great deal: some are about the whole light profile, some about the
centre (bulge size, bulge shape), some about faint structure in the outskirts (arms, their count and their
winding). So here, as with the queries of a set-prediction decoder, 10 learned query tokens are appended to
the 128 image tokens, one per question, and they take part in all the attention layers (sequence 138). After
the final layer norm, the answers of question q are read from query token q alone. A dense layer maps every
query token to 30 logits; a fixed 0/1 mask keeps the logits of a token's own question and sums over the
tokens. That is the same as one separate linear head per question. Then come 30 sigmoids and the masked MSE
of the baseline. The loss and the output rule are unchanged; only where each answer is read from changes.

Recipe unchanged: AdamW 0.05, warm-up to 5e-4 over 5% then a cosine to zero, batch 128, float32, no
augmentation.
"""

import functools
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "per-question query tokens: 10 learned query tokens appended to the 128 log-polar tokens, attended through all blocks; each question's answers read from its own token (separate linear head) instead of from the mean of the image tokens"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "half-resolution image resampled bilinearly onto a log-polar grid centred on the galaxy (radii 1.5..64 px log-spaced x 128 angles, RGB, pixel/255), cut into 8x8 cells = 8 radial bands x 16 angular sectors = 128 tokens, learned positions, plus 10 learned question query tokens"
FORMULATION_OUTPUT = "one query token per question; after the encoder, question q's answers are sigmoid outputs of a linear head on query token q only; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values (each read from its question's query token) are the 30 vote fractions as they are; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 128
SEQUENCE_LENGTH = 138

LP_ROWS = 64
LP_COLS = 128
R_MIN = 1.5
R_MAX = 64.0
CELL = 8
N_QUESTIONS = 10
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


@functools.lru_cache(maxsize=4)
def _grid(side):
    c = (side - 1) / 2.0
    r = R_MIN * (R_MAX / R_MIN) ** (np.arange(LP_ROWS) / (LP_ROWS - 1))
    th = 2.0 * np.pi * np.arange(LP_COLS) / LP_COLS
    y = c + r[:, None] * np.sin(th)[None, :]
    x = c + r[:, None] * np.cos(th)[None, :]
    y0 = np.clip(np.floor(y).astype(np.int64), 0, side - 2)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, side - 2)
    wy = (y - y0).astype(np.float32)[..., None]
    wx = (x - x0).astype(np.float32)[..., None]
    return y0, x0, wy, wx


def view(img):
    half = np.asarray(img.reduce(2), dtype=np.float32)[:, :, :3]
    y0, x0, wy, wx = _grid(half.shape[0])
    a = half[y0, x0]
    b = half[y0, x0 + 1]
    c = half[y0 + 1, x0]
    d = half[y0 + 1, x0 + 1]
    out = (1.0 - wy) * ((1.0 - wx) * a + wx * b) + wy * ((1.0 - wx) * c + wx * d)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    return np.stack([view(_SPLIT.image(int(i))) for i in rows]), _SPLIT.targets[rows]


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


def ownership_mask(questions):
    """(10, 30) 0/1 matrix: row q marks the answers of question q, in the order of the 30 outputs."""
    mask = np.zeros((len(questions), sum(len(a) for a in questions.values())), np.float32)
    lo = 0
    for q, answers in enumerate(questions.values()):
        mask[q, lo:lo + len(answers)] = 1.0
        lo += len(answers)
    return mask


def build_encoder(mask):
    import keras
    from keras import layers, ops

    n_q, n_out = mask.shape

    class AddPositions(layers.Layer):
        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    class QuestionQueries(layers.Layer):
        """Appends one learned query token per question to the image tokens."""

        def build(self, shape):
            self.queries = self.add_weight(shape=(1, n_q, shape[-1]), name="queries",
                                           initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            q = ops.zeros_like(tokens[:, :n_q, :]) + self.queries
            return ops.concatenate([tokens, q], axis=1)

        def compute_output_shape(self, shape):
            return (shape[0], shape[1] + n_q, shape[2])

    class TakeQueries(layers.Layer):
        def call(self, tokens):
            return tokens[:, -n_q:, :]

        def compute_output_shape(self, shape):
            return (shape[0], n_q, shape[2])

    class OwnAnswers(layers.Layer):
        """(B, 10, 30) logits per query token -> (B, 30): each answer taken from its own question's token."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._mask = mask

        def call(self, per_token):
            return ops.sum(per_token * self._mask[None], axis=1)

        def compute_output_shape(self, shape):
            return (shape[0], n_out)

    image = keras.Input((LP_ROWS, LP_COLS, 3), name="log_polar_image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, CELL, strides=CELL, padding="valid", name="patch_projection")(x)
    x = layers.Reshape(((LP_ROWS // CELL) * (LP_COLS // CELL), WIDTH))(x)
    x = AddPositions(name="positions")(x)
    x = QuestionQueries(name="question_queries")(x)
    for _ in range(DEPTH):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.MultiHeadAttention(num_heads=HEADS, key_dim=WIDTH // HEADS)(h, h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dense(MLP_UNITS, activation="gelu")(h)
        h = layers.Dense(WIDTH)(h)
        x = layers.Add()([x, h])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = TakeQueries(name="take_queries")(x)
    x = layers.Dense(n_out, name="answer_logits")(x)
    x = OwnAnswers(name="own_answers")(x)
    out = layers.Activation("sigmoid", name="answers")(x)
    return keras.Model(image, out, name="log_polar_query_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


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
    model = build_encoder(ownership_mask(ctx.questions))
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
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
        return np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n]

    return {"predict": predict, "model": model}
