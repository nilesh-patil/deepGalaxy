"""Symmetry in the recipe: rotation/mirror augmentation and symmetry-averaged prediction. One change
against candidate b85842e8db9e: the recipe, that is, how training views are fed and how the prediction
is taken. Formulation, network and loss are unchanged.

A galaxy has no preferred orientation or handedness, and none of the 30 answers depends on either. On
the log-polar grid both symmetries are exact and free:
  * a rotation by k * 360/128 degrees is a cyclic shift of the 128 angle columns by k;
  * a mirror image is a reversal of the angle columns.
The network of b85842e8db9e is already exactly invariant to shifts by whole sectors (multiples of 8
columns). It is NOT invariant to two things:
  * shifts inside a sector, which move pixels between neighbouring tokens;
  * mirroring, because its attention bias distinguishes +d from -d and its cell projection sees
    oriented pixels.
So there are 8 x 2 = 16 distinct views of every galaxy, and each gives a slightly different answer.

What changes:
  * Training: each loader process gives every galaxy a random cyclic shift (0..127) and a random mirror,
    right after computing its log-polar view (a column gather in numpy, negligible next to the jpeg
    decode). The main loop and the GPU see the same throughput as before. This also keeps the 7200 s
    run, which passes over the split about 60 times, from memorising one fixed orientation.
  * Prediction: the final head is averaged over the 16 views (shift 0..7 x mirror). Rotation is exact on
    the grid, so these are in-distribution views of the same galaxy. The average removes the part of the
    error that depends on how the galaxy happened to fall on the sector boundaries. It costs 16 forward
    passes of a 64-image batch, a fraction of a second.
"""

import functools
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "the galaxy's rotation/mirror symmetry used in the recipe: loaders give every training view a random exact rotation (cyclic angle shift 0..127) and mirror (angle reversal), and prediction averages the final head over the 16 views (in-sector shift 0..7 x mirror) the network is not already invariant to"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "masked MSE on the vote fractions of asked questions (final head) + 0.3 x the same for each of two intermediate heads (after blocks 2 and 4)"
FORMULATION_INPUT = "half-res image resampled to a log-polar grid on the galaxy centre (64 log radii 1.5..64 px x 128 angles, RGB/255), randomly rotated (cyclic angle shift) and mirrored (angle reversal) in training, stacked with 4 half-cell-shifted copies (angle +-4 cyclic, radius +-4) = 15 channels, cut into 8x8 cells = 8 bands x 16 sectors = 128 tokens; positions: learned per band + learned attention bias on (query band, key band, cyclic sector offset)"
FORMULATION_OUTPUT = "30 independent sigmoid outputs read from the mean of the 128 output tokens of block 6, plus two auxiliary 30-sigmoid heads on the token means after blocks 2 and 4; masked MSE against the vote fractions on all three"
OUTPUT_RULE = "the final head's 30 sigmoid values (last 30 of the 90 outputs) averaged over 16 views of the galaxy (cyclic angle shift 0..7 columns x mirror or not), clipped to 0..1; the intermediate heads are ignored; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 128
SEQUENCE_LENGTH = 128

LP_ROWS = 64
LP_COLS = 128
R_MIN = 1.5
R_MAX = 64.0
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
AUX_AFTER = (1, 3)       # block indices (0-based): after blocks 2 and 4
AUX_WEIGHT = 0.3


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
    """The log-polar view of one 424 px image as a (64, 128, 3) uint8 array: rows = radius, columns = angle."""
    half = np.asarray(img.reduce(2), dtype=np.float32)[:, :, :3]
    y0, x0, wy, wx = _grid(half.shape[0])
    a = half[y0, x0]
    b = half[y0, x0 + 1]
    c = half[y0 + 1, x0]
    d = half[y0 + 1, x0 + 1]
    out = (1.0 - wy) * ((1.0 - wx) * a + wx * b) + wy * ((1.0 - wx) * c + wx * d)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def view_columns(shift, mirror):
    """Column order of the view rotated by `shift` angle steps, then mirrored (angle reversal) if asked."""
    cols = (np.arange(LP_COLS) - shift) % LP_COLS
    if mirror:
        cols = (-cols) % LP_COLS
    return cols


def augment(x, rng):
    """Per galaxy: rotation by a random k of 128 angle steps (cyclic column shift), then a mirror with
    probability 1/2 (column reversal). x: (B, 64, 128, 3) uint8."""
    b = len(x)
    k = rng.integers(0, LP_COLS, size=b)
    mirror = rng.integers(0, 2, size=b).astype(bool)
    cols = (np.arange(LP_COLS)[None, :] - k[:, None]) % LP_COLS
    cols = np.where(mirror[:, None], (-cols) % LP_COLS, cols)
    out = x[np.arange(b)[:, None], :, cols]          # (B, 128 angles, 64 radii, 3)
    return np.ascontiguousarray(out.transpose(0, 2, 1, 3))


_SPLIT = None
_RNG = None


def _init_worker(split, seed):
    global _SPLIT, _RNG
    _SPLIT = split
    _RNG = np.random.default_rng([seed, os.getpid()])


def _load_batch(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    return augment(x, _RNG), _SPLIT.targets[rows]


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

    def read_out(tokens, name):
        h = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_norm")(tokens)
        h = layers.GlobalAveragePooling1D(name=f"{name}_mean")(h)
        return layers.Dense(n_outputs, activation=output_activation, name=name)(h)

    image = keras.Input((LP_ROWS, LP_COLS, 3), name="log_polar_image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedCopies(name="shifted_copies")(x)
    x = layers.Conv2D(WIDTH, CELL, strides=CELL, padding="valid", name="patch_projection")(x)
    x = layers.Reshape((N_BANDS * N_SECTORS, WIDTH))(x)     # token n = band * 16 + sector
    x = RadialPositions(name="radial_positions")(x)
    heads_out = []
    for i in range(DEPTH):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = CyclicRelativeAttention(WIDTH, HEADS, name=f"cyclic_attention_{i}")(h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dense(MLP_UNITS, activation="gelu")(h)
        h = layers.Dense(WIDTH)(h)
        x = layers.Add()([x, h])
        if i in AUX_AFTER:
            heads_out.append(read_out(x, f"aux_answers_{i + 1}"))
    heads_out.append(read_out(x, "answers"))
    out = layers.Concatenate(axis=-1, name="all_heads")(heads_out)    # (B, 90): [block 2 | block 4 | final]
    return keras.Model(image, out, name="log_polar_symmetric_recipe_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def deep_loss(y_true, y_pred):
    """y_true is the (B, 30) targets tiled three times; the last 30 columns are the final head."""
    final = masked_mse(y_true[:, 60:90], y_pred[:, 60:90])
    aux = masked_mse(y_true[:, 0:30], y_pred[:, 0:30]) + masked_mse(y_true[:, 30:60], y_pred[:, 30:60])
    return final + AUX_WEIGHT * aux


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, 1))
    feed = batches(pool, len(split))
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=deep_loss)
    stop_before = 20 if ctx.train_seconds >= 300 else 8
    while ctx.time_left() > stop_before:
        x, y = next(feed)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), np.tile(np.asarray(y, np.float32), (1, 3)),
                                    return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    tta_columns = [view_columns(k, m) for m in (False, True) for k in range(CELL)]

    def predict(images):
        x = np.stack([view(im) for im in images])
        n = len(x)
        if n < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.uint8)])
        total = np.zeros((len(x), 30), np.float64)
        for cols in tta_columns:
            xv = np.ascontiguousarray(x[:, :, cols]).astype(np.float32)
            total += np.asarray(model.predict_on_batch(xv), dtype=np.float64)[:, 60:90]
        out = total[:n] / len(tta_columns)
        return np.clip(out, 0.0, 1.0)

    return {"predict": predict, "model": model}
