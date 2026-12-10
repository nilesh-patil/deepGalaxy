"""Masked-token reconstruction as a joint auxiliary objective. One change against candidate a63fff774b23: an
auxiliary objective, trained in the same forward pass as the labels.

The labels are noisy and a transformer trained from scratch has no prior about what images look like.
Masked modelling (arXiv:2111.06377) gives it a dense self-supervised signal from every image: predict hidden
pixels from the visible context. Spirals, bars and discs are continuous structures in radius and angle, so
filling in a hidden cell from its neighbours is exactly the kind of local and contextual knowledge the labels
need. Here it is used jointly and cheaply. There is no second pass and no separate decoder.
  * In training, 32 of the 128 tokens of every galaxy (25%, a fresh random draw each time) are replaced,
    after the linear cell projection and before the band positions, by one learned mask token. Each masked
    token still gets its band code, and the attention bias still tells it where it sits.
  * The final tokens feed two heads: the usual mean pool -> 30 sigmoids (masked MSE on the vote fractions,
    from this partly hidden view), and a linear pixel head on every token -> the 8x8x3 pixels of its cell.
  * Reconstruction loss: MSE against the cell pixels normalised per cell (zero mean, unit variance, as MAE
    does), on the hidden cells only. Weight 0.1.
  * Prediction: no token is hidden (the mask input is all zeros), and only the 30 sigmoids are used.
Hiding tokens also regularises the label head, much like dropout over tokens.

Inside the model the cell pixels are cut from the input with plain reshapes and transposes. Nothing is
trained there. Everything else is a63fff774b23: log-polar tokens, band positions, the cyclic relative attention
bias, 6 blocks of width 192, AdamW, cosine schedule, batch 128, float32, no augmentation.
"""

import functools
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "joint masked-token modelling: in training 25% of the log-polar tokens are replaced by a learned mask token and a linear head reconstructs their per-cell-normalised pixels (weight 0.1) alongside the label loss, in one forward pass; nothing hidden at prediction"
CATEGORY = "auxiliary objective"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "masked MSE on the vote fractions of asked questions (from the 25%-masked view) + 0.1 x MSE of the reconstructed per-cell-normalised pixels of the masked tokens"
FORMULATION_INPUT = "half-resolution image resampled bilinearly onto a log-polar grid centred on the galaxy (radii 1.5..64 px log-spaced x 128 angles, RGB, pixel/255), cut into 8x8 cells = 8 radial bands x 16 angular sectors = 128 tokens, 32 random tokens replaced by a learned mask token in training; positions = learned code per radial band + learned attention bias on (query band, key band, cyclic sector difference)"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 128 output tokens, masked MSE against the vote fractions; plus a linear pixel head per token reconstructing hidden cells"
OUTPUT_RULE = "the 30 sigmoid values of the unmasked view are the 30 vote fractions as they are; the reconstruction output is ignored; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 128
SEQUENCE_LENGTH = 128

LP_ROWS = 64
LP_COLS = 128
R_MIN = 1.5
R_MAX = 64.0
CELL = 8
N_BANDS = LP_ROWS // CELL      # 8
N_SECTORS = LP_COLS // CELL    # 16
N_TOKENS = N_BANDS * N_SECTORS
N_HIDDEN = 32
RECON_WEIGHT = 0.1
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


def hidden_mask(rng, b):
    """(b, 128) float32, exactly N_HIDDEN ones per row at random token positions."""
    pick = np.argsort(rng.random((b, N_TOKENS)), axis=1)[:, :N_HIDDEN]
    m = np.zeros((b, N_TOKENS), np.float32)
    np.put_along_axis(m, pick, 1.0, axis=1)
    return m


def build_encoder():
    import keras
    from keras import layers, ops

    class MaskTokens(layers.Layer):
        """Replaces the tokens marked 1 in the mask by one learned mask token."""

        def build(self, shapes):
            self.mask_token = self.add_weight(shape=(shapes[0][-1],), name="mask_token",
                                              initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, m = inputs
            m = m[..., None]
            return tokens * (1.0 - m) + m * self.mask_token[None, None, :]

        def compute_output_shape(self, shapes):
            return shapes[0]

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
            self.n_tokens = N_TOKENS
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

    class ReconstructionError(layers.Layer):
        """Per galaxy: mean squared error between predicted and per-cell-normalised true pixels, over the
        hidden cells. Cells are cut from the input in token order (n = band * 16 + sector)."""

        def call(self, inputs):
            pred, pixels, m = inputs
            p = ops.reshape(pixels, (-1, N_BANDS, CELL, N_SECTORS, CELL, 3))
            p = ops.transpose(p, (0, 1, 3, 2, 4, 5))
            p = ops.reshape(p, (-1, N_TOKENS, CELL * CELL * 3))
            mean = ops.mean(p, axis=-1, keepdims=True)
            var = ops.var(p, axis=-1, keepdims=True)
            p = (p - mean) / ops.sqrt(var + 1e-6)
            err = ops.mean((pred - p) ** 2, axis=-1)                    # (B, 128)
            per = ops.sum(err * m, axis=-1) / ops.maximum(ops.sum(m, axis=-1), 1.0)
            return per[:, None]

        def compute_output_shape(self, shapes):
            return (shapes[0][0], 1)

    image = keras.Input((LP_ROWS, LP_COLS, 3), name="log_polar_image")
    hidden = keras.Input((N_TOKENS,), name="hidden_tokens")
    pixels = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, CELL, strides=CELL, padding="valid", name="patch_projection")(pixels)
    x = layers.Reshape((N_TOKENS, WIDTH))(x)     # token n = band * 16 + sector
    x = MaskTokens(name="mask_tokens")([x, hidden])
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
    pooled = layers.GlobalAveragePooling1D()(x)
    answers = layers.Dense(30, activation="sigmoid", name="answers")(pooled)
    recon = layers.Dense(CELL * CELL * 3, name="pixel_head")(x)
    err = ReconstructionError(name="reconstruction_error")([recon, pixels, hidden])
    return keras.Model([image, hidden], [answers, err], name="log_polar_cyclic_masked_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def reconstruction_loss(y_true, y_pred):
    from keras import ops

    return ops.mean(y_pred)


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
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=[masked_mse, reconstruction_loss], loss_weights=[1.0, RECON_WEIGHT])
    mask_rng = np.random.default_rng(1)
    dummy = np.zeros((BATCH, 1), np.float32)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        x, y = next(feed)
        m = hidden_mask(mask_rng, len(x))
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch([x.astype(np.float32), m], [y.astype(np.float32), dummy], return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    no_mask = np.zeros((PREDICT_BATCH, N_TOKENS), np.float32)

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.float32)
        n = len(x)
        if n < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
        out = model.predict_on_batch([x, no_mask])
        return np.clip(np.asarray(out[0], dtype=np.float64)[:n], 0.0, 1.0)

    return {"predict": predict, "model": model}
