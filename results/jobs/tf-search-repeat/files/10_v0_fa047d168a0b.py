"""More passes over the data, each one different. One change against candidate a63fff774b23: the recipe
(how batches are fed, augmented and run). The formulation and the network are unchanged.

Why. The earlier throughput file (f00b70d86d35) cached the log-polar views and ran in bfloat16. It saw 2.7x
more galaxies, its training loss fell to 0.029, and its validation RMSE got WORSE (0.1898 against 0.1869).
So the network memorises the training split once it sees it about 30 times. On the log-polar grid an
augmentation costs nothing:
  * a rotation of the galaxy by k * 360/128 degrees is exactly a cyclic shift of the 128 angle columns by k;
  * a mirror image is exactly a reversal of the angle columns.
The equivariant network of a63fff774b23 is already exactly invariant to shifts by whole sectors (multiples
of 8 columns). It is not invariant to shifts inside a sector, which move pixels between neighbouring
tokens, and it is not invariant to mirroring, because its attention bias distinguishes +d from -d. Those
are the transforms this augmentation supplies, at every batch, for free.

What changes, all of it recipe:
  * First pass: 7 loader processes decode a random permutation of the split once. Each view is trained on
    and written into a uint8 RAM cache (N, 64, 128, 3), about 4.2 GB. Then the loaders stop, and batches
    are random rows of the cache.
  * Every batch, whether it comes from the loaders or from the cache, gets a random cyclic angle shift in
    0..127 and a random mirror per galaxy. This is a column gather in numpy on the main thread.
  * bfloat16 mixed precision. The attention logits, the softmax, the layer norms and the output layer stay
    in float32.
Network, loss, optimiser and schedule: exactly a63fff774b23.
"""

import functools
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "best file a63fff774b23 with a recipe for more, varied passes: one decode pass fills a uint8 RAM cache of the log-polar views, bfloat16 mixed precision, and every batch gets a free random rotation (cyclic angle shift 0..127) and mirror (angle reversal) so the extra passes do not overfit"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "half-resolution image resampled bilinearly onto a log-polar grid centred on the galaxy (radii 1.5..64 px log-spaced x 128 angles, RGB, pixel/255), randomly rotated (cyclic angle shift) and mirrored (angle reversal) in training, cut into 8x8 cells = 8 radial bands x 16 angular sectors = 128 tokens; positions = learned code per radial band + learned attention bias on (query band, key band, cyclic sector difference)"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 128 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values are the 30 vote fractions as they are (clipped to 0..1); nothing is renormalised within a question"
TOKENS_PER_IMAGE = 128
SEQUENCE_LENGTH = 128

LP_ROWS = 64
LP_COLS = 128
R_MIN = 1.5
R_MAX = 64.0
CELL = 8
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
AHEAD = 24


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


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_views(rows):
    return np.stack([view(_SPLIT.image(int(i))) for i in rows])


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class ToUnit(layers.Layer):
        """uint8 pixels -> pixel / 255 in the compute precision."""

        def call(self, x):
            return ops.cast(x, self.compute_dtype) * (1.0 / 255.0)

    class RadialPositions(layers.Layer):
        """One learned vector per radial band, shared by the 16 sectors of that band."""

        def build(self, shape):
            self.table = self.add_weight(shape=(N_BANDS, shape[-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            t = ops.cast(self.table, tokens.dtype)
            return tokens + ops.repeat(t, N_SECTORS, axis=0)[None]

    class CyclicRelativeAttention(layers.Layer):
        """Multi-head self-attention with a learned logit bias per head on
        (band of query, band of key, (sector of key - sector of query) mod N_SECTORS).
        Logits and softmax in float32."""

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
            dt = x.dtype
            qkv = ops.matmul(x, ops.cast(self.qkv_kernel, dt)) + ops.cast(self.qkv_bias, dt)
            qkv = ops.reshape(qkv, (-1, n, 3, h, d))
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            logits = ops.cast(ops.einsum("bihd,bjhd->bhij", q, k), "float32") * (1.0 / float(np.sqrt(d)))
            table = ops.cast(self.bias_table, "float32")
            bias = ops.reshape(ops.take(table, self._bias_index, axis=1), (1, h, n, n))
            attn = ops.cast(ops.softmax(logits + bias, axis=-1), dt)
            out = ops.einsum("bhij,bjhd->bihd", attn, v)
            out = ops.reshape(out, (-1, n, self.width))
            return ops.matmul(out, ops.cast(self.out_kernel, dt)) + ops.cast(self.out_bias, dt)

        def compute_output_shape(self, shape):
            return shape

    image = keras.Input((LP_ROWS, LP_COLS, 3), dtype="uint8", name="log_polar_image")
    x = ToUnit(name="to_unit")(image)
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
    out = layers.Dense(n_outputs, activation=output_activation, dtype="float32", name="answers")(x)
    return keras.Model(image, out, name="log_polar_cyclic_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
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
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)

    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    rng = np.random.default_rng(0)
    aug_rng = np.random.default_rng(1)
    order = rng.permutation(n)
    pad = (-n) % BATCH
    first_pass = np.concatenate([order, order[:pad]]).reshape(-1, BATCH)
    pending = deque()
    submitted = 0

    def top_up():
        nonlocal submitted
        while len(pending) < AHEAD and submitted < len(first_pass):
            rows = first_pass[submitted]
            pending.append((rows, pool.apply_async(_load_views, (rows,))))
            submitted += 1

    top_up()                                     # decoding starts while the model is built and compiled
    cache = np.empty((n, LP_ROWS, LP_COLS, 3), np.uint8)

    def cached_rows():
        while True:
            perm = rng.permutation(n)
            for lo in range(0, n - BATCH + 1, BATCH):
                yield np.sort(perm[lo:lo + BATCH])

    from_cache = cached_rows()

    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)

    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        if pending:
            rows, job = pending.popleft()
            x = job.get()
            cache[rows] = x
            top_up()
            if not pending and pool is not None:   # first pass complete: every row is in the cache
                pool.terminate()
                pool = None
        else:
            rows = next(from_cache)
            x = cache[rows]
        x = augment(x, aug_rng)
        y = targets[rows]
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    if pool is not None:
        pool.terminate()

    def predict(images):
        x = np.stack([view(im) for im in images])
        n_img = len(x)
        if n_img < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n_img,) + x.shape[1:], np.uint8)])
        return np.clip(np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n_img], 0.0, 1.0)

    return {"predict": predict, "model": model}
