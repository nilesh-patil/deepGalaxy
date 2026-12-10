"""Rotation and flip symmetry added to rung 0 (patch_sigmoid). Only the recipe changes; the sequence, the
network and the answer are unchanged.

Why: a galaxy has no preferred orientation, so the vote fractions of a rotated or mirrored galaxy are the
vote fractions of the original. Rung 0 shows the transformer the same fixed 128 px view of every galaxy about
19 times in 20 minutes. A plain transformer has no built-in locality or symmetry, so it can memorise those
views. Here every training image is turned to a fresh random angle and mirrored half of the time, so it never
sees the same view twice. At prediction the model's outputs on the 8 dihedral views (4 right-angle rotations,
each with and without a mirror) are averaged.

The training image: the 424 px jpeg is decoded in full and averaged over 2x2 blocks (212 px). It is rotated
about its centre by a uniform random angle in [0, 360) degrees (bilinear, PIL, inside the loader processes),
mirrored left-right with probability 1/2, and the central 128 px are kept. The corners that rotation leaves
empty are outside that crop: the 128 px square reaches 90.5 px from the centre and the 212 px image always
covers 106 px. The prediction image is the plain central 128 px view, as in rung 0, plus its 7 other dihedral
transforms (numpy array flips and transposes, no resampling).

Everything else is rung 0: an 8x8 grid of 16 px patches, linear patch embedding, learned positions, 6 pre-norm
blocks of width 192 (3 heads, MLP 768), a mean over the 64 tokens, 30 sigmoid outputs, masked MSE, AdamW (weight
decay 0.05, warm-up to 5e-4 over 5% of the budget, cosine to zero), batch 128, float32, 7 loader processes.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "rung 0 + rotation/flip symmetry: random-angle rotation and mirror of every training image in the loader, mean over the 8 dihedral views at prediction"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly rotated (any angle) and mirrored when training, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "mean of the 30 sigmoid values over the 8 dihedral views (4 right-angle rotations x mirror) of the centre view; nothing is renormalised within a question"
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
N_VIEWS = 8            # dihedral views averaged at prediction
WORKERS = 7            # loader processes


def centre(arr):
    lo = (arr.shape[0] - VIEW) // 2
    return arr[lo:lo + VIEW, lo:lo + VIEW, :3]


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array (no augmentation)."""
    return centre(np.asarray(img.reduce(2)))


def augmented_view(img, rng):
    """The centre view after a random rotation by any angle and a random left-right mirror."""
    from PIL import Image

    half = img.reduce(2)                                   # 2x2 block average: 212 px
    half = half.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
    arr = centre(np.asarray(half))
    if rng.random() < 0.5:
        arr = arr[:, ::-1, :]
    return np.ascontiguousarray(arr)


def dihedral(x):
    """The 8 dihedral transforms of a (n, H, W, C) batch, stacked into (8 * n, H, W, C)."""
    out = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        out.append(r)
        out.append(r[:, :, ::-1, :])
    return np.concatenate(out, axis=0)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None
_RNG = None


def _init_worker(split):
    global _SPLIT, _RNG
    _SPLIT = split
    _RNG = np.random.default_rng(os.getpid())


def _load_batch(rows):
    x = np.stack([augmented_view(_SPLIT.image(int(i)), _RNG) for i in rows])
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
    stop_before = 20 if ctx.train_seconds >= 300 else 8   # seconds kept back so that train() returns in time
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
        views = np.ascontiguousarray(dihedral(x))                      # (8 * 64, 128, 128, 3)
        out = np.asarray(model.predict_on_batch(views), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:n], 0.0, 1.0)

    return {"predict": predict, "model": model}
