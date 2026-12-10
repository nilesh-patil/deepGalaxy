"""Rung 0 with finer tokens: the same 128 px centre view cut into 8 px patches instead of 16 px.

Everything is rung 0 (the reference candidate) except the tokenisation. The 424 px jpeg is decoded in full
and averaged over 2x2 pixel blocks (212 px). The central 128 px are kept, which is the central 256 px of the
original at half resolution. Three colour bands, pixel values divided by 255, no augmentation.

What changes: the view is cut into a 16 x 16 grid of 8 px patches (8 x 8 x 3 = 192 numbers each) rather than
an 8 x 8 grid of 16 px patches. That gives 256 tokens instead of 64. A single linear map takes each patch to
the model width. It is written as a convolution with kernel = stride = 8, padding valid, no activation. A
learned position vector is added to every token. There is no class token.

Why: a transformer trained from random weights has no built-in locality. A 16 px half-resolution patch
covers 32 px of the original, which is coarse next to spiral arms, bars and bulges. With smaller patches the
attention layers do the spatial mixing that the linear patch map cannot. At 64 tokens the GPU is far from
busy (about 1 GFLOP per training image at 2,800 images/s), and the decoding loader processes likely set the
pace. Four times the tokens should therefore cost little throughput.

The network, the answer and the recipe are unchanged from rung 0:
  * 6 pre-norm encoder blocks of width 192, 3 heads (key size 64), MLP 768 with GELU, a final layer norm,
    the mean over the output tokens, 30 sigmoid outputs, and masked MSE on the vote fractions.
  * AdamW (weight decay 0.05), batch 128, warm-up to 5e-4 over 5% of the budget, then a cosine to zero.
  * float32, 7 loader processes.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "rung 0 with 8 px patches instead of 16 px: a 16x16 grid of 256 finer tokens from the same 128 px centre view"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255) cut into a 16x16 grid of 8 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 256 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values are the 30 vote fractions as they are; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 256
SEQUENCE_LENGTH = 256

VIEW = 128             # side of the centre view the network sees, in half-resolution pixels
PATCH = 8
GRID = VIEW // PATCH   # 16 patches a side
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05          # share of the time budget spent on the linear warm-up
PREDICT_BATCH = 64
WORKERS = 7            # loader processes


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))    # 2x2 block average: 212 px
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    return np.stack([view(_SPLIT.image(int(i))) for i in rows]), _SPLIT.targets[rows]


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
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, padding="valid",
                      name="patch_projection")(x)   # a linear map of every 8x8x3 patch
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
    x = layers.GlobalAveragePooling1D()(x)   # the mean over the 256 output tokens
    out = layers.Dense(n_outputs, activation=output_activation, name="answers")(x)
    return keras.Model(image, out, name="patch_encoder")


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def rate(done):
    """Learning rate after the share ``done`` of the time budget: linear warm-up, then a cosine to zero."""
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
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
    stop_before = 15 if ctx.train_seconds >= 300 else 5   # seconds kept back so that train() returns in time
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
        if n < PREDICT_BATCH:   # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
        return np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n]

    return {"predict": predict, "model": model}
