"""Candidate 77cfa9d4bbec with a finer tokenisation: the one change is the patch size, 16 px -> 8 px.

Everything else is unchanged from the best file so far. The input is the central 256 px of the image at half
resolution (128 px, RGB, pixel/255). Training views get a random element of the dihedral group of the square,
and the test prediction is the mean over all 8 of them. Then a linear patch embedding, learned positions, 6
pre-norm encoder blocks of width 192 (3 heads, MLP 768), the mean over the output tokens, 30 sigmoid outputs
and masked MSE on the vote fractions of asked questions. The recipe is AdamW (weight decay 0.05), batch 128,
warm-up to 5e-4 over 5% of the budget, a cosine to zero, float32.

What changes: the 128 px view is cut into a 16 x 16 grid of 8 px patches, so 256 tokens instead of 64. Each
token is a flattened 8 x 8 x 3 patch (192 numbers) under one linear projection, written as a single Conv2D with
kernel = stride = 8, padding "valid" and no activation.

Why: the worst questions are spiral-winding, has-spiral-arms, spiral-arm-count and bulge-shape. They depend on
thin structure such as arms, bars and the edge of a bulge. At 16 px per token that structure has to be pulled
out of one linear map of a coarse patch, and a transformer trained from nothing has no locality prior to help
it. With 8 px tokens the spatial reasoning moves into attention between tokens, which is the part a
transformer is built for. The cost is a 4x longer sequence. In the baseline the GPU work per image is small
and the run is probably bound by the loader, so the slowdown should be modest. The 8 px grid stays aligned
under the 90-degree rotations and the flips, so the augmentation is still an exact permutation of tokens.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "8 px patches instead of 16 px (16x16 grid, 256 tokens) on the dihedral-augmented 128 px centre view, so attention rather than the patch projection resolves arms, bars and bulges"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly rotated by a multiple of 90 deg and mirrored in training, cut into a 16x16 grid of 8 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 256 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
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
PREDICT_BATCH = 64     # images per prediction call; 8 views each go through the network at once
N_VIEWS = 8
WORKERS = 7            # loader processes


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


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None
_RNG = None


def _init_worker(split):
    global _SPLIT, _RNG
    _SPLIT = split
    _RNG = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))


def _load_batch(rows):
    ks = _RNG.integers(0, N_VIEWS, size=len(rows))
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
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, padding="valid", name="patch_projection")(x)   # a linear map of every 8x8x3 patch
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
    stop_before = 20 if ctx.train_seconds >= 300 else 8   # seconds kept back so that train() returns in time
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
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:n], 0.0, 1.0)

    return {"predict": predict, "model": model}
