"""The best file with the galaxy turned into a sequence on a polar grid: the one change is the tokenisation.

The network, the answer, the loss and the recipe are those of the dihedral file (77cfa9d4bbec). That is a
linear patch embedding, learned positions, 6 pre-norm encoder blocks of width 192 (3 heads, MLP 768), the
mean over the 64 output tokens, 30 sigmoid outputs, masked MSE on the vote fractions of asked questions,
AdamW (weight decay 0.05), batch 128, warm-up to 5e-4 over 5% of the budget, a cosine to zero, float32.

What changes is how a galaxy becomes a sequence. The 424 px image is decoded in full and averaged over 2x2
blocks (212 px). It is then resampled with bilinear weights on a polar grid centred on the image centre:
* 64 radii, evenly spaced from 0 to 72 half-resolution pixels (the central 288 px of the original);
* 256 angles, evenly spaced over the full circle.
This gives a (64, 256, 3) polar image. One linear projection (a Conv2D with kernel = stride = (8, 32)) cuts
it into 8 radial bands x 8 angular sectors of 45 degrees. That makes 64 tokens of 8 x 32 x 3 = 768 numbers,
the same count and size as before. Each token is an annular sector. The galaxy centre gets the finest
sampling, and the outskirts are seen as whole rings.

Why: a galaxy on the sky has no preferred orientation. On this grid a rotation of the galaxy is a cyclic
shift of the polar image along the angle axis, and a mirror is a reversal of that axis. Both are exact
index permutations, with no new interpolation. So in training every view gets a random cyclic shift by
any of the 256 angle steps (rotations in steps of 1.4 degrees, not just 90) and a random mirror. A shift
that is not a multiple of 32 also moves the sector boundaries, so the model sees the same galaxy cut
into tokens in many different ways. At prediction the 8 views of shift 0/64/128/192 samples x mirror
(the dihedral group of the square, as before) are averaged.

Resampling is done in the loader processes with precomputed index and weight tables. It is a plain
gather and a weighted sum.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "polar tokens: 212 px half-res image resampled on a 64-radius x 256-angle grid around the centre, cut into 8 radial bands x 8 sectors; rotation is a cyclic shift, trained with random any-angle shift + mirror"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 144
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "half-res image (212 px, RGB) bilinearly resampled on a polar grid (64 radii to 72 px x 256 angles) about the centre; 8x8 patches of 8 radii x 32 angles = annular-sector tokens, learned positions; random cyclic angle shift + mirror in training"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over 8 views (angle shifts of 0/90/180/270 deg x mirror) are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

HALF = 212             # side of the half-resolution image
CENTRE = (HALF - 1) / 2.0
N_RADII = 64
N_ANGLES = 256
RADIUS = 72.0          # outer radius of the polar grid, in half-resolution pixels
PATCH_R = 8            # radii per token
PATCH_A = 32           # angles per token (45 degrees)
GRID_R = N_RADII // PATCH_R    # 8 radial bands
GRID_A = N_ANGLES // PATCH_A   # 8 angular sectors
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


def _polar_tables():
    """Flat pixel indices (n, 4) and bilinear weights (n, 4) of every polar sample, radius-major."""
    r = (np.arange(N_RADII) + 0.5) * RADIUS / N_RADII
    th = 2.0 * np.pi * np.arange(N_ANGLES) / N_ANGLES
    yy = CENTRE + r[:, None] * np.sin(th)[None, :]
    xx = CENTRE + r[:, None] * np.cos(th)[None, :]
    y0 = np.floor(yy).astype(np.int64)
    x0 = np.floor(xx).astype(np.int64)
    fy = (yy - y0).astype(np.float32)
    fx = (xx - x0).astype(np.float32)
    idx = np.stack([y0 * HALF + x0, y0 * HALF + x0 + 1, (y0 + 1) * HALF + x0, (y0 + 1) * HALF + x0 + 1], -1)
    wts = np.stack([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx], -1)
    return idx.reshape(-1, 4), wts.reshape(-1, 4).astype(np.float32)


IDX, WTS = _polar_tables()


def polar(img):
    """The polar view of one 424 px image as a (64, 256, 3) uint8 array (rows: radius, columns: angle)."""
    half = np.asarray(img.reduce(2))[:, :, :3].astype(np.float32)   # 2x2 block average: 212 px
    flat = half.reshape(-1, 3)
    out = np.einsum("nk,nkc->nc", WTS, flat[IDX])
    return np.clip(out + 0.5, 0, 255).astype(np.uint8).reshape(N_RADII, N_ANGLES, 3)


def turn(p, shift, mirror):
    """Rotate (cyclic shift along angle) and optionally mirror (reverse the angle axis) a polar view."""
    a = np.arange(N_ANGLES)
    if mirror:
        a = (-a) % N_ANGLES
    a = (a + int(shift)) % N_ANGLES
    return p[:, a]


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None
_RNG = None


def _init_worker(split):
    global _SPLIT, _RNG
    _SPLIT = split
    _RNG = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))


def _load_batch(rows):
    shifts = _RNG.integers(0, N_ANGLES, size=len(rows))
    mirrors = _RNG.integers(0, 2, size=len(rows))
    x = np.stack([turn(polar(_SPLIT.image(int(i))), s, m) for i, s, m in zip(rows, shifts, mirrors)])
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

    image = keras.Input((N_RADII, N_ANGLES, 3), name="polar_image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    # a linear map of every 8 radii x 32 angles x 3 band annular sector
    x = layers.Conv2D(WIDTH, (PATCH_R, PATCH_A), strides=(PATCH_R, PATCH_A), padding="valid",
                      name="patch_projection")(x)
    x = layers.Reshape((GRID_R * GRID_A, WIDTH))(x)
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
    return keras.Model(image, out, name="polar_encoder")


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

    tta = [(s, m) for m in (0, 1) for s in (0, N_ANGLES // 4, N_ANGLES // 2, 3 * N_ANGLES // 4)]

    def predict(images):
        base = [polar(im) for im in images]
        n = len(base)
        blank = np.zeros((N_RADII, N_ANGLES, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - n)   # one fixed shape, so the prediction step is compiled once
        # layout: view k of image i at row k * PREDICT_BATCH + i
        x = np.stack([turn(p, s, m) for s, m in tta for p in base]).astype(np.float32)
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:n], 0.0, 1.0)

    return {"predict": predict, "model": model}
