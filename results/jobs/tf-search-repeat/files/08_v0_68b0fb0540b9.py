"""Rotation/mirror consistency on the log-polar sequence. One change against candidate e67a5bb3b9b8: an
auxiliary objective trained jointly with the main loss.

The sequence, the network and the main loss are e67a5bb3b9b8:
  * log-polar 64 x 128 view of the 128 px centre disc, 8 x 8 cells = 128 tokens, learned positions
  * 6 pre-norm blocks of width 192, mean over the tokens, 30 sigmoids
  * masked MSE on the untransformed view

What is added: every galaxy of the batch also goes through the network as a second view. On the log-polar
grid (128 evenly spaced angles about the image centre) a rotation of the galaxy by k * 360/128 degrees is
EXACTLY a cyclic shift of the angle columns by k. A mirror image is EXACTLY a reversal of the angle columns
(column j -> column -j mod 128). So the loader makes the second view for free, without resampling: a random
shift k in 0..127 and a random mirror, never the identity. That is 255 transforms against the 7 that the
square grid of rung 0 allows.

The auxiliary loss is the mean squared difference between the 30 outputs of the two views, with weight 1 and
gradients through both views. No label is applied to the transformed view.

The earlier consistency file (2dc573b1fdea) did this with rot90/flips on the square patch grid and gained
0.0017 RMSE over rung 0. This file asks whether the same objective also helps the log-polar sequence, where
it can use every angle.

Output rule: unchanged, the 30 sigmoids of the untransformed view. There is no test-time augmentation.
Recipe: unchanged (AdamW 0.05, warm-up to 5e-4 over 5% then a cosine to zero, 128 galaxies per step, float32).
"""

import functools
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "log-polar tokens plus a joint consistency loss: outputs for the galaxy and for an exact random rotation (cyclic angle shift, any of 128) and optional mirror (angle reversal) must agree (MSE, weight 1); labels only on the original view"
CATEGORY = "auxiliary objective"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "masked MSE on the vote fractions of asked questions (original view) + 1.0 x MSE between the 30 outputs of the original and of a randomly rotated/mirrored log-polar view"
FORMULATION_INPUT = "half-resolution image resampled bilinearly onto a log-polar grid centred on the galaxy (radii 1.5..64 px log-spaced x 128 angles, RGB, pixel/255), cut into 8x8 cells = 8 radial bands x 16 angular sectors = 128 tokens, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs read from the mean of the 128 output tokens; masked MSE against the vote fractions, plus a rotation/mirror consistency term between two views of each galaxy"
OUTPUT_RULE = "the 30 sigmoid values of the untransformed view are the 30 vote fractions as they are; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 128
SEQUENCE_LENGTH = 128

LP_ROWS = 64
LP_COLS = 128
R_MIN = 1.5
R_MAX = 64.0
CELL = 8
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128            # galaxies per step; the network sees 2 x BATCH views
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
WORKERS = 7
CONSISTENCY_WEIGHT = 1.0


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


def rotate_mirror(a, k, mirror):
    """Rotation by k angle steps, then optionally the mirror image, of a (rows, angles, C) log-polar view."""
    cols = (np.arange(LP_COLS) - k) % LP_COLS
    if mirror:
        cols = (-cols) % LP_COLS
    return a[:, cols]


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows, seed):
    rng = np.random.default_rng(seed)
    orig = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    other = []
    for o in orig:
        mirror = bool(rng.integers(2))
        k = int(rng.integers(0, LP_COLS)) if mirror else int(rng.integers(1, LP_COLS))   # never the identity
        other.append(rotate_mirror(o, k, mirror))
    return np.concatenate([orig, np.stack(other)]), _SPLIT.targets[rows]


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
            pending.append(pool.apply_async(_load_batch, (next(source), int(rng.integers(1 << 31)))))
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

    image = keras.Input((LP_ROWS, LP_COLS, 3), name="log_polar_image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, CELL, strides=CELL, padding="valid", name="patch_projection")(x)
    x = layers.Reshape(((LP_ROWS // CELL) * (LP_COLS // CELL), WIDTH))(x)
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
    return keras.Model(image, out, name="log_polar_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def label_plus_consistency(y_true, y_pred):
    """First half of the batch: original views (labelled). Second half: the same galaxies rotated/mirrored."""
    from keras import ops

    b = y_pred.shape[0] // 2
    p, q = y_pred[:b], y_pred[b:]
    label = masked_mse(y_true[:b], p)
    consistency = ops.mean((p - q) ** 2)
    return label + CONSISTENCY_WEIGHT * consistency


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
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=label_plus_consistency)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        x, t = next(feed)
        y = np.concatenate([t, t])          # same length as the 2 x BATCH views; only the first half is used as labels
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(t), float(logs["loss"]))   # galaxies decoded this step (each seen as two views)
    pool.terminate()

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.float32)
        n = len(x)
        if n < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
        return np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n]

    return {"predict": predict, "model": model}
