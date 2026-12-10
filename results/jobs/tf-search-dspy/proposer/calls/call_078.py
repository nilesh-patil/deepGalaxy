"""Rung 0 with the orientation symmetry of the task given to the model as data (one change: the recipe).

A galaxy has no preferred orientation: rotating it by a multiple of 90 degrees or mirroring it leaves every
vote fraction unchanged. A transformer trained from random weights has no built-in sense of that, and in a
20-minute budget it sees each training image about 19 times, so it is likely to memorise. This file keeps the
sequence, the network, the loss and the schedule of rung 0 exactly as they are and changes only how images are
presented:

* training: every image the loader processes cut is put through one of the 8 symmetries of the square
  (rot90 by k = 0..3, optionally mirrored), chosen at random per image, as a plain numpy array operation on
  the uint8 128 px view. It costs next to nothing against the jpeg decode.
* prediction: the model's 30 sigmoid outputs are averaged over all 8 symmetric views of the image.

The image: the 424 px jpeg is decoded in full, averaged over 2x2 pixel blocks (212 px), and the central
128 px are kept. Three colour bands, pixel values divided by 255.

The sequence: an 8 x 8 grid of 16 px patches, one linear map per patch (a convolution with kernel = stride =
16, valid padding, no activation), learned positions, 64 tokens, no class token.

The network: 6 pre-norm encoder blocks of width 192, 3 heads, MLP 768 with GELU, final layer norm, mean over
the tokens, 30 sigmoid outputs, masked MSE.

The recipe: AdamW (weight decay 0.05), batch 128, linear warm-up to 5e-4 over 5% of the time budget then a
cosine to zero; float32; 7 loader processes.
"""

import multiprocessing
from collections import deque

import numpy as np

IDEA = "rung 0 plus random dihedral augmentation (8 rotations/mirrorings of the square) in training and the mean over all 8 views at prediction"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly rotated by a multiple of 90 degrees and/or mirrored in training, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the mean of the 30 sigmoid values over the 8 rotated/mirrored views of the image; nothing is renormalised within a question"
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


def symmetry(a, k, mirror):
    """One of the 8 symmetries of the square applied to an (H, W, C) or (N, H, W, C) array."""
    axes = (0, 1) if a.ndim == 3 else (1, 2)
    out = np.rot90(a, k, axes=axes)
    if mirror:
        out = np.flip(out, axis=axes[1])
    return np.ascontiguousarray(out)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None
_RNG = None


def _init_worker(split):
    global _SPLIT, _RNG
    _SPLIT = split
    _RNG = np.random.default_rng()


def _load_batch(rows):
    out = []
    for i in rows:
        v = view(_SPLIT.image(int(i)))
        out.append(symmetry(v, int(_RNG.integers(4)), bool(_RNG.integers(2))))
    return np.stack(out), _SPLIT.targets[rows]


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
        total = np.zeros((PREDICT_BATCH, 30), np.float64)
        for k in range(4):
            for mirror in (False, True):
                total += np.asarray(model.predict_on_batch(symmetry(x, k, mirror)), dtype=np.float64)
        return np.clip(total[:n] / 8.0, 0.0, 1.0)

    return {"predict": predict, "model": model}
