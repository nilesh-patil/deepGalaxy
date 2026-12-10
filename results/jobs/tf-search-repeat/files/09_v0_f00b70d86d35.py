"""Throughput recipe for the log-polar sequence. One change against candidate e67a5bb3b9b8: the recipe that
feeds and runs the same model, so that it sees more galaxies within the same wall-clock budget.

The formulation and the network are exactly e67a5bb3b9b8:
  * log-polar 64 x 128 view of the 128 px centre disc, 8 x 8 cells = 128 tokens, learned positions
  * 6 pre-norm blocks of width 192, 3 heads, MLP 768
  * mean pool, 30 sigmoids, masked MSE
  * AdamW 0.05, warm-up to 5e-4 over 5% then a cosine to zero, batch 128, no augmentation

e67a5bb3b9b8 ran at 1,544 images/s against 2,811 for rung 0, so it saw the training split only about 10
times. Each image there costs a full jpeg decode, a block average and a bilinear log-polar resample in the
loader, and a float32 step over 128 tokens on the GPU. This file attacks both sides:
  * First pass: the 7 loader processes go once through a random permutation of the whole split. Every view
    they return is trained on AND written into a uint8 RAM cache of (N, 64, 128, 3), about 4.2 GB. After the
    pass the loaders are shut down. From then on the batches are random rows of the cache: no decode, all 8
    CPUs free, and uint8 sent to the GPU (4x less to copy).
  * The model runs in bfloat16 mixed precision (variables, layer norms and the output layer in float32).
    That halves the memory traffic of a small, memory-bound network.
The views in the cache are bit-identical to what the loaders make, so the model sees the same data. Only the
speed changes.
"""

import functools
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "log-polar file e67a5bb3b9b8 with a faster recipe: one decode pass fills a uint8 RAM cache of the log-polar views (then loaders stop and batches come from RAM) and the model runs in bfloat16 mixed precision, to see more galaxies in the same budget"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "half-resolution image resampled bilinearly onto a log-polar grid centred on the galaxy (radii 1.5..64 px log-spaced x 128 angles, RGB, pixel/255), cut into 8x8 cells = 8 radial bands x 16 angular sectors = 128 tokens, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 128 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values are the 30 vote fractions as they are; nothing is renormalised within a question"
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
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
WORKERS = 7
AHEAD = 24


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


def _load_views(rows):
    return np.stack([view(_SPLIT.image(int(i))) for i in rows])


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class ToUnit(layers.Layer):
        """uint8 pixels -> pixel / 255 in the compute precision."""

        def call(self, x):
            return ops.cast(x, self.compute_dtype) * (1.0 / 255.0)

    class AddPositions(layers.Layer):
        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + ops.cast(self.table, tokens.dtype)

    image = keras.Input((LP_ROWS, LP_COLS, 3), dtype="uint8", name="log_polar_image")
    x = ToUnit(name="to_unit")(image)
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
    out = layers.Dense(n_outputs, activation=output_activation, dtype="float32", name="answers")(x)
    return keras.Model(image, out, name="log_polar_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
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
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)

    # first pass: a permutation of all rows (last batch topped up from the start), decoded by the loaders
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    pad = (-n) % BATCH
    first_pass = np.concatenate([order, order[:pad]]).reshape(-1, BATCH)
    pending = deque()
    submitted = 0

    def top_up():
        nonlocal submitted
        while len(pending) < AHEAD and submitted < len(first_pass):
            rows = first_pass[submitted]
            pending.append((rows, pool.apply_async(_load_views, (rows,))))
            submitted += 1

    top_up()                                     # decoding starts while the model is built and compiled
    cache = np.empty((n, LP_ROWS, LP_COLS, 3), np.uint8)

    def cached_rows():
        while True:
            perm = rng.permutation(n)
            for lo in range(0, n - BATCH + 1, BATCH):
                yield np.sort(perm[lo:lo + BATCH])

    from_cache = cached_rows()

    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)

    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        if pending:
            rows, job = pending.popleft()
            x = job.get()
            cache[rows] = x
            top_up()
            if not pending and pool is not None:   # first pass complete: every row is in the cache
                pool.terminate()
                pool = None
        else:
            rows = next(from_cache)
            x = cache[rows]
        y = targets[rows]
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    if pool is not None:
        pool.terminate()

    def predict(images):
        x = np.stack([view(im) for im in images])
        n_img = len(x)
        if n_img < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n_img,) + x.shape[1:], np.uint8)])
        return np.clip(np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n_img], 0.0, 1.0)

    return {"predict": predict, "model": model}
