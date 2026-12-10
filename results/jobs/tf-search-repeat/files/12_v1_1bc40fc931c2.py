"""Vote fractions as histograms. One change against candidate a63fff774b23: how the answer is posed and
trained.

The baseline regresses each of the 30 vote fractions with a sigmoid and an MSE. For a network trained from
scratch, a regression loss gives a weak, low-dimensional gradient. Posing the regression as classification
over value bins, with targets smoothed by a Gaussian (the "HL-Gauss" histogram loss), has been reported to
train deep networks, including small attention networks, faster and more robustly. Each answer gets a full
distribution of mass to move, rather than one number.

Here:
  * every answer has 21 bins with centres 0, 0.05, ..., 1 (bin edges -0.025 .. 1.025);
  * the target of an asked cell with fraction f is a Gaussian N(f, sigma) with sigma = 0.75 bin widths,
    integrated over the bins and renormalised;
  * the loss is the cross-entropy between that target and a softmax over the cell's 21 logits, averaged
    over the asked cells (unasked cells, NaN targets, are left out, as before);
  * the network ends in one Dense layer with 30 x 21 logits, read from the mean of the 128 tokens.
Output: the expected value of each answer's bin distribution, sum_b softmax_b * centre_b. It is not
renormalised within a question.

The sequence and network are a63fff774b23 unchanged: log-polar tokens, band positions, cyclic relative
attention bias, 6 blocks of width 192, AdamW, cosine schedule, batch 128, float32, no augmentation.
"""

import functools
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "each of the 30 vote fractions posed as a 21-bin classification with Gaussian-smoothed targets (histogram / HL-Gauss cross-entropy) instead of a sigmoid regression; prediction = expected bin value"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "cross-entropy between a softmax over 21 value bins per answer and the vote fraction smeared into the bins by a Gaussian (sigma 0.75 bin), averaged over asked cells"
FORMULATION_INPUT = "half-resolution image resampled bilinearly onto a log-polar grid centred on the galaxy (radii 1.5..64 px log-spaced x 128 angles, RGB, pixel/255), cut into 8x8 cells = 8 radial bands x 16 angular sectors = 128 tokens; positions = learned code per radial band + learned attention bias on (query band, key band, cyclic sector difference)"
FORMULATION_OUTPUT = "30 x 21 logits read from the mean of the 128 output tokens: per answer a softmax over 21 bins of the vote fraction (centres 0..1 step 0.05), trained with cross-entropy against Gaussian-smoothed targets on asked cells"
OUTPUT_RULE = "per answer, the expectation of its 21-bin softmax, sum of probability x bin centre (centres 0, 0.05, ..., 1); nothing is renormalised within a question"
TOKENS_PER_IMAGE = 128
SEQUENCE_LENGTH = 128

LP_ROWS = 64
LP_COLS = 128
R_MIN = 1.5
R_MAX = 64.0
CELL = 8
N_BANDS = LP_ROWS // CELL      # 8
N_SECTORS = LP_COLS // CELL    # 16
N_ANSWERS = 30
N_BINS = 21
BIN_WIDTH = 1.0 / (N_BINS - 1)
CENTRES = np.linspace(0.0, 1.0, N_BINS).astype(np.float32)
EDGES = np.linspace(-0.5 * BIN_WIDTH, 1.0 + 0.5 * BIN_WIDTH, N_BINS + 1).astype(np.float32)
SIGMA = 0.75 * BIN_WIDTH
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


def build_encoder():
    import keras
    from keras import layers, ops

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
    out = layers.Dense(N_ANSWERS * N_BINS, name="answer_bin_logits")(x)   # answer a, bin b at a * N_BINS + b
    return keras.Model(image, out, name="log_polar_cyclic_histogram_encoder")


def histogram_ce(y_true, y_pred):
    """y_true (B, 30) vote fractions with NaN for unasked cells; y_pred (B, 30 * N_BINS) logits."""
    from keras import ops

    logits = ops.reshape(y_pred, (-1, N_ANSWERS, N_BINS))
    mask = ops.isfinite(y_true)
    t = ops.where(mask, y_true, 0.0)[..., None]                         # (B, 30, 1)
    edges = ops.array(EDGES, dtype="float32")                             # (N_BINS + 1,)
    cdf = 0.5 * (1.0 + ops.erf((edges - t) * (1.0 / (SIGMA * float(np.sqrt(2.0))))))
    probs = cdf[..., 1:] - cdf[..., :-1]
    probs = probs / ops.maximum(ops.sum(probs, axis=-1, keepdims=True), 1e-8)
    ce = -ops.sum(probs * ops.log_softmax(logits, axis=-1), axis=-1)     # (B, 30)
    m = ops.cast(mask, "float32")
    return ops.sum(ce * m) / ops.maximum(ops.sum(m), 1.0)


def to_fractions(logits):
    z = np.asarray(logits, dtype=np.float64).reshape(-1, N_ANSWERS, N_BINS)
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    return np.clip(p @ CENTRES.astype(np.float64), 0.0, 1.0)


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
    model = build_encoder()
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=histogram_ce)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        x, y = next(feed)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y.astype(np.float32), return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.float32)
        n = len(x)
        if n < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
        return to_fractions(model.predict_on_batch(x))[:n]

    return {"predict": predict, "model": model}
