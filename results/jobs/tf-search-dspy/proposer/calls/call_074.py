"""Rung 0 plus dihedral augmentation: the plain patch transformer, with the orientation of each galaxy
randomised during training and averaged out at test time.

The one change against patch_sigmoid: the recipe. A galaxy has no preferred orientation, so its vote
fractions do not change under the 8 symmetries of the square (4 rotations by 90 degrees, each with or
without a mirror flip). A transformer trained from random weights has no built-in sense of that, and
rung 0 shows it each image about 19 times in exactly the same pose. In this file every training image
gets one of the 8 symmetries, drawn at random each time it is loaded. These are exact permutations of
the pixels of the square crop: no interpolation, nearly free in the loader. At prediction time the
model is run on all 8 versions of the view and the 8 outputs are averaged.

Everything else is as in rung 0. The image: the 424 px jpeg is decoded in full and averaged over 2x2
blocks (212 px), and the central 128 px are kept. The sequence: an 8 x 8 grid of 16 px patches, a
linear patch embedding and learned positions. The network: 6 pre-norm blocks of width 192 with 3 heads
and an MLP of 768, mean pool, then 30 sigmoid outputs. The loss: masked MSE. The schedule: AdamW
(weight decay 0.05), batch 128, warm-up to 5e-4 over 5% of the budget, then a cosine to zero. float32.
7 loader processes.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "rung 0 + random dihedral augmentation (8 flips/90-degree rotations) in training and 8-fold dihedral test-time averaging: orientation carries no information"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly flipped/rotated by multiples of 90 degrees in training, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values, averaged over the 8 dihedral versions of the view, are the 30 vote fractions; nothing is renormalised within a question"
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
PREDICT_BATCH = 64
WORKERS = 7            # loader processes


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))    # 2x2 block average: 212 px
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(a, k):
    """Symmetry number k (0..7) of the square applied to an (H, W, C) array."""
    if k >= 4:
        a = a[:, ::-1, :]
    return np.ascontiguousarray(np.rot90(a, k % 4, axes=(0, 1)))


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None
_RNG = None


def _init_worker(split):
    global _SPLIT, _RNG
    _SPLIT = split
    _RNG = np.random.default_rng(os.getpid())


def _load_batch(rows):
    ks = _RNG.integers(0, 8, size=len(rows))
    x = np.stack([dihedral(view(_SPLIT.image(int(i))), int(k)) for i, k in zip(rows, ks)])
    return x, _SPLIT.targets[rows]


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
    stop_before = 25 if ctx.train_seconds >= 300 else 12   # seconds kept back so that train() returns in time
    while ctx.time_left() > stop_before:
        x, y = next(feed)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        base = np.stack([view(im) for im in images])
        n = len(base)
        total = np.zeros((n, 30), np.float64)
        for k in range(8):   # average over the 8 symmetries of the square
            x = np.stack([dihedral(a, k) for a in base]).astype(np.float32)
            if n < PREDICT_BATCH:   # one fixed shape, so the prediction step is compiled once
                x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
            total += np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n]
        return np.clip(total / 8.0, 0.0, 1.0)

    # compile the prediction step inside the budget, so the first real call is fast
    model.predict_on_batch(np.zeros((PREDICT_BATCH, VIEW, VIEW, 3), np.float32))

    return {"predict": predict, "model": model}
