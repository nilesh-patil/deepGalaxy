"""Sampling matched to the log-polar spacing. One change against candidate 4daef36666e1: which pixels the
log-polar samples are read from.

Until now every one of the 64 x 128 samples was read bilinearly from the 2x2 block-averaged (212 px)
image. On a log-polar grid the spacing between neighbouring samples grows with radius: about 0.05 R
along the angle and 0.06 R along the radius. That causes two problems.
  * Centre (R < 20 half-res px). Samples are closer than one half-res pixel. The grid repeats
    interpolated values and never sees the full-resolution detail of the bulge, which matters for
    bulge size, bulge shape and roundness.
  * Outskirts (R ~ 64 half-res px). Samples are 3-4 half-res pixels apart. Bilinear reads there alias
    the faint, thin structure of spiral arms: an arm can fall between samples or flicker in and out.

Here each ring is read from the level of a small image pyramid whose pixel matches the ring's sample
spacing:
  * level 0, the 424 px image (spacing < 2 full px): rings out to R ~ 40 full px, 44 of the 64 rings;
  * level 1, the 2x2 block average (spacing 2..4): R ~ 40..80, 12 rings;
  * level 2, the 4x4 block average (spacing > 4): R ~ 80..128, 8 rings.
The block averages come from PIL reduce, a box filter, so the outer samples are local means and not
point reads. The covered disc is the same as before: radii 3..128 full-res px, that is 1.5..64 half-res
px. Rows, angles, cells, the 5-copy shifted-patch stack, the network, the loss and the recipe are
exactly 4daef36666e1. The resampling is plain numpy in the loader processes.
"""

import functools
import multiprocessing
from collections import deque

import numpy as np

IDEA = "resolution-matched log-polar sampling: each ring read from the pyramid level whose pixel matches its sample spacing (full-res 424 px for the inner 44 rings, 2x2 block mean for the next 12, 4x4 block mean for the outer 8) instead of bilinear reads of the half-res image everywhere; sharper bulge, unaliased arms, same disc and grid"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 256
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "log-polar grid on the galaxy centre (64 log radii 3..128 full-res px x 128 angles, RGB/255), each ring read bilinearly from the pyramid level matched to its sample spacing (full res / 2x2 mean / 4x4 mean), stacked with 4 half-cell-shifted copies (angle +-4 cyclic, radius +-4) = 15 channels, cut into 8x8 cells = 8 bands x 16 sectors = 128 tokens; positions: learned per band + learned attention bias on (query band, key band, cyclic sector offset)"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 128 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values are the 30 vote fractions as they are; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 128
SEQUENCE_LENGTH = 128

LP_ROWS = 64
LP_COLS = 128
R_MIN = 1.5          # in half-res px, as before (3 full-res px)
R_MAX = 64.0         # in half-res px, as before (128 full-res px)
LEVELS = (1, 2, 4)   # pyramid reduction factors
CELL = 8
SHIFT = CELL // 2
N_BANDS = LP_ROWS // CELL      # 8
N_SECTORS = LP_COLS // CELL    # 16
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
def _plan(side):
    """For an image of side `side` (full-res px), the rings grouped by pyramid level:
    tuple of (factor, row_lo, row_hi, y0, x0, wy, wx) with bilinear indices into that level."""
    centre = side / 2.0                       # continuous coordinate of the image centre
    scale = side / 212.0                      # full-res px per half-res px of the earlier files
    radius = scale * R_MIN * (R_MAX / R_MIN) ** (np.arange(LP_ROWS) / (LP_ROWS - 1))
    th = 2.0 * np.pi * np.arange(LP_COLS) / LP_COLS
    spacing = radius * 2.0 * np.pi / LP_COLS
    level = np.clip(np.floor(np.log2(np.maximum(spacing, 1.0))), 0, len(LEVELS) - 1).astype(np.int64)
    level = np.maximum.accumulate(level)      # monotone in radius, so each level is a contiguous block of rows
    plan = []
    for lv, f in enumerate(LEVELS):
        rows = np.nonzero(level == lv)[0]
        if len(rows) == 0:
            continue
        sub = side // f
        r = radius[rows]
        y = (centre + r[:, None] * np.sin(th)[None, :]) / f - 0.5
        x = (centre + r[:, None] * np.cos(th)[None, :]) / f - 0.5
        y0 = np.clip(np.floor(y).astype(np.int64), 0, sub - 2)
        x0 = np.clip(np.floor(x).astype(np.int64), 0, sub - 2)
        wy = np.clip(y - y0, 0.0, 1.0).astype(np.float32)[..., None]
        wx = np.clip(x - x0, 0.0, 1.0).astype(np.float32)[..., None]
        plan.append((f, int(rows[0]), int(rows[-1]) + 1, y0, x0, wy, wx))
    return tuple(plan)


def view(img):
    """The log-polar view of one 424 px image as a (64, 128, 3) uint8 array: rows = radius, columns = angle."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    side = min(img.size)
    out = np.empty((LP_ROWS, LP_COLS, 3), np.float32)
    for f, lo, hi, y0, x0, wy, wx in _plan(side):
        a = np.asarray(img if f == 1 else img.reduce(f))[:, :, :3]
        p00 = a[y0, x0].astype(np.float32)
        p01 = a[y0, x0 + 1].astype(np.float32)
        p10 = a[y0 + 1, x0].astype(np.float32)
        p11 = a[y0 + 1, x0 + 1].astype(np.float32)
        out[lo:hi] = (1.0 - wy) * ((1.0 - wx) * p00 + wx * p01) + wy * ((1.0 - wx) * p10 + wx * p11)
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


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class ShiftedCopies(layers.Layer):
        """(B, 64, 128, C) -> (B, 64, 128, 5C): the view, rolled +-SHIFT along the angle (cyclic) and
        shifted +-SHIFT along the radius (edge row repeated). Plain array operations, no weights."""

        def call(self, x):
            s = SHIFT
            ang_plus = ops.roll(x, s, axis=2)
            ang_minus = ops.roll(x, -s, axis=2)
            rad_out = ops.concatenate([ops.repeat(x[:, :1], s, axis=1), x[:, :-s]], axis=1)
            rad_in = ops.concatenate([x[:, s:], ops.repeat(x[:, -1:], s, axis=1)], axis=1)
            return ops.concatenate([x, ang_plus, ang_minus, rad_out, rad_in], axis=-1)

        def compute_output_shape(self, shape):
            return tuple(shape[:-1]) + (shape[-1] * 5,)

    class RadialPositions(layers.Layer):
        """One learned vector per radial band, shared by the 16 sectors of that band."""

        def build(self, shape):
            self.table = self.add_weight(shape=(N_BANDS, shape[-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + ops.repeat(self.table, N_SECTORS, axis=0)[None]

    class CyclicRelativeAttention(layers.Layer):
        """Multi-head self-attention with a learned logit bias per head on
        (band of query, band of key, (sector of key - sector of query) mod N_SECTORS)."""

        def __init__(self, width, heads, **kwargs):
            super().__init__(**kwargs)
            self.width = width
            self.heads = heads
            self.head_dim = width // heads
            self.n_tokens = N_BANDS * N_SECTORS
            band = np.repeat(np.arange(N_BANDS), N_SECTORS)
            sector = np.tile(np.arange(N_SECTORS), N_BANDS)
            index = ((band[:, None] * N_BANDS + band[None, :]) * N_SECTORS
                     + (sector[None, :] - sector[:, None]) % N_SECTORS)
            self._bias_index = index.reshape(-1).astype(np.int32)

        def build(self, shape):
            w = self.width
            self.qkv_kernel = self.add_weight(shape=(w, 3 * w), initializer="glorot_uniform", name="qkv_kernel")
            self.qkv_bias = self.add_weight(shape=(3 * w,), initializer="zeros", name="qkv_bias")
            self.out_kernel = self.add_weight(shape=(w, w), initializer="glorot_uniform", name="out_kernel")
            self.out_bias = self.add_weight(shape=(w,), initializer="zeros", name="out_bias")
            self.bias_table = self.add_weight(shape=(self.heads, N_BANDS * N_BANDS * N_SECTORS),
                                              initializer="zeros", name="bias_table")

        def call(self, x):
            n, h, d = self.n_tokens, self.heads, self.head_dim
            qkv = ops.matmul(x, self.qkv_kernel) + self.qkv_bias
            qkv = ops.reshape(qkv, (-1, n, 3, h, d))
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            logits = ops.einsum("bihd,bjhd->bhij", q, k) * (1.0 / float(np.sqrt(d)))
            bias = ops.reshape(ops.take(self.bias_table, self._bias_index, axis=1), (1, h, n, n))
            attn = ops.softmax(logits + bias, axis=-1)
            out = ops.einsum("bhij,bjhd->bihd", attn, v)
            out = ops.reshape(out, (-1, n, self.width))
            return ops.matmul(out, self.out_kernel) + self.out_bias

        def compute_output_shape(self, shape):
            return shape

    image = keras.Input((LP_ROWS, LP_COLS, 3), name="log_polar_image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedCopies(name="shifted_copies")(x)
    x = layers.Conv2D(WIDTH, CELL, strides=CELL, padding="valid", name="patch_projection")(x)
    x = layers.Reshape((N_BANDS * N_SECTORS, WIDTH))(x)     # token n = band * 16 + sector
    x = RadialPositions(name="radial_positions")(x)
    for i in range(DEPTH):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = CyclicRelativeAttention(WIDTH, HEADS, name=f"cyclic_attention_{i}")(h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dense(MLP_UNITS, activation="gelu")(h)
        h = layers.Dense(WIDTH)(h)
        x = layers.Add()([x, h])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(n_outputs, activation=output_activation, name="answers")(x)
    return keras.Model(image, out, name="log_polar_pyramid_encoder")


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
    model = build_encoder(30, "sigmoid")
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
