"""The best file (candidate 80cf30826068: d7eb6ceb3b44 pipeline with bf16, uint8 input, uint8 memmap view cache,
dihedral augmentation, 8-view test-time mean, plus shifted patch tokenisation) with ONE change: the grid on
which the galaxy is cut into tokens.

The network body, the answer (30 sigmoids, masked MSE), the cache pipeline, the recipe, the shifted patch
tokenisation, the dihedral augmentation of the cached views and the 8-view test-time mean are unchanged.

What changes: polar tokenisation. The cached 128 px view is resampled on the GPU, with a parameter-free layer
of plain array operations (bilinear gathers, no trained weights), onto a polar grid centred on the galaxy:
64 radii (1 px apart, 0.5 .. 63.5 px) x 256 angles (1.4 deg apart). This polar image is cut into 8 radial x
8 angular patches of 8 radii x 32 angles, so still 64 tokens and a sequence of 64. As in the best file, every
patch is stacked with four copies of the polar image shifted by half a patch (4 radii, 16 angles) along the
diagonals of the polar grid; the angle axis wraps around, the radius axis is zero filled. Each token is a
flattened 8 x 32 x 15 = 3840-number patch, layer-normalised and taken to the model width by ONE Dense layer.

Why it should help a data- and time-starved transformer:
  * Galaxy morphology is organised around the centre: bulge, bar and core in the inner rings, disk, arms and
    their winding in the outer rings. On a polar grid, the token row says "how far out" and the column says
    "which direction". A spiral arm becomes a slanted line across the angle axis. Its winding shows as the slope
    of that line.
  * A rotation of the galaxy is a circular shift along the angle axis. In training, every image gets a random
    angle offset of 0..360 deg added to the sampling grid, which is a continuous rotation augmentation at no
    extra cost. The cartesian pipeline offered only the 4 right-angle rotations. A galaxy has no preferred
    orientation, and the network sees each galaxy only a few times, so the extra free augmentation matters.
  * The tokens are of roughly equal area on the sky (an inner-ring token covers about 200 px^2, an outer-ring
    token about 370 px^2). The corners of the 128 px view, outside the inscribed circle, are dropped. They
    hold mostly sky.
At test, no angle offset is applied, and the 8 dihedral views are averaged as before.

Expected speed cost: four gathers of 128 x 64 x 256 x 3 values per batch and the polar shifts, all small next
to the transformer blocks. About 5-10% fewer images per second than the best file.
"""

import math
import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file with polar tokenisation: the view resampled on a 64-radius x 256-angle polar grid around the centre, cut into 8x8 patches of 8 radii x 32 angles (with the shifted patch copies, angle axis wrapping), and a random angle offset in training so any rotation is a free shift"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB, pixel/255), random dihedral transform in training, bilinearly resampled onto a polar grid of 64 radii x 256 angles centred on the galaxy (random angle offset in training), concatenated with 4 copies shifted half a patch along the polar diagonals (angle wraps, radius zero filled; 15 channels), cut into 8x8 patches of 8 radii x 32 angles; each flattened 3840-number patch is layer-normalised and linearly embedded, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image, with no angle offset, are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
CENTRE = (VIEW - 1) / 2.0
N_RADII = 64
N_ANGLES = 256
PATCH_R = 8
PATCH_T = 32
GRID_R = N_RADII // PATCH_R
GRID_T = N_ANGLES // PATCH_T
N_TOKENS = GRID_R * GRID_T
SHIFT_R = PATCH_R // 2
SHIFT_T = PATCH_T // 2
N_COPIES = 5
PATCH_DIM = PATCH_R * PATCH_T * 3 * N_COPIES
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 5


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(v, k):
    """Element k (0..7) of the dihedral group applied to the last three axes (H, W, C)."""
    v = np.rot90(v, k % 4, axes=(-3, -2))
    if k >= 4:
        v = np.flip(v, axis=-2)
    return v


def augment(x, rng):
    """A random dihedral element for every image of a (B, H, W, C) batch."""
    ks = rng.integers(0, N_VIEWS, size=len(x))
    out = np.empty_like(x)
    for k in range(N_VIEWS):
        sel = np.nonzero(ks == k)[0]
        if len(sel):
            out[sel] = dihedral(x[sel], k)
    return out


def cache_path(nbytes):
    """A new file in the first writable place with room for the cache."""
    for d in (os.getcwd(), tempfile.gettempdir(), "/var/tmp"):
        try:
            if os.access(d, os.W_OK) and shutil.disk_usage(d).free > nbytes + (2 << 30):
                fd, path = tempfile.mkstemp(suffix=".views", dir=d)
                os.close(fd)
                return path
        except OSError:
            continue
    raise RuntimeError("no room for the view cache")


_SPLIT = None
_CACHE = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, VIEW, VIEW, 3))


def _load_and_store(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return rows, x


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    radii = ((np.arange(N_RADII, dtype=np.float32) + 0.5) * (CENTRE + 0.5) / N_RADII).reshape(1, N_RADII, 1)
    angles = (np.arange(N_ANGLES, dtype=np.float32) * (2.0 * np.pi / N_ANGLES)).reshape(1, 1, N_ANGLES)
    channel = np.arange(3, dtype=np.int32).reshape(1, 1, 1, 3)

    class PolarShiftedPatches(layers.Layer):
        """uint8 view -> bilinear polar resampling around the centre (random angle offset in training) ->
        polar image + 4 diagonal half-patch shifts (angle wraps, radius zero filled) -> flattened patches.
        Parameter-free: only array operations."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.seed_gen = keras.random.SeedGenerator(7)

        def call(self, image, training=None):
            img = ops.cast(image, "float32") / 255.0
            flat = ops.reshape(img, (-1, VIEW * VIEW * 3))
            offset = ops.zeros_like(img[:, :1, :1, 0])
            if training:
                b = ops.shape(img)[0]
                offset = offset + keras.random.uniform((b, 1, 1), minval=0.0, maxval=2.0 * math.pi,
                                                       seed=self.seed_gen)
            theta = angles + offset
            cx = CENTRE + radii * ops.cos(theta)
            cy = CENTRE - radii * ops.sin(theta)
            cx = ops.clip(cx, 0.0, VIEW - 1.0)
            cy = ops.clip(cy, 0.0, VIEW - 1.0)
            x0 = ops.clip(ops.floor(cx), 0.0, VIEW - 2.0)
            y0 = ops.clip(ops.floor(cy), 0.0, VIEW - 2.0)
            wx = ops.expand_dims(ops.clip(cx - x0, 0.0, 1.0), -1)
            wy = ops.expand_dims(ops.clip(cy - y0, 0.0, 1.0), -1)
            x0i = ops.cast(x0, "int32")
            y0i = ops.cast(y0, "int32")

            def gather(yi, xi):
                idx = ops.expand_dims(yi * VIEW + xi, -1) * 3 + channel
                vals = ops.take_along_axis(flat, ops.reshape(idx, (-1, N_RADII * N_ANGLES * 3)), axis=1)
                return ops.reshape(vals, (-1, N_RADII, N_ANGLES, 3))

            p = ((1.0 - wy) * (1.0 - wx) * gather(y0i, x0i)
                 + (1.0 - wy) * wx * gather(y0i, x0i + 1)
                 + wy * (1.0 - wx) * gather(y0i + 1, x0i)
                 + wy * wx * gather(y0i + 1, x0i + 1))

            def shifted(dr, dt):
                q = ops.roll(p, dt, axis=2)
                q = ops.pad(q, [[0, 0], [SHIFT_R, SHIFT_R], [0, 0], [0, 0]])
                return q[:, SHIFT_R + dr:SHIFT_R + dr + N_RADII, :, :]

            copies = [
                p,
                shifted(-SHIFT_R, -SHIFT_T),
                shifted(-SHIFT_R, SHIFT_T),
                shifted(SHIFT_R, -SHIFT_T),
                shifted(SHIFT_R, SHIFT_T),
            ]
            x = ops.concatenate(copies, axis=-1)
            x = ops.reshape(x, (-1, GRID_R, PATCH_R, GRID_T, PATCH_T, 3 * N_COPIES))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, N_TOKENS, PATCH_DIM))

        def compute_output_shape(self, shape):
            return (shape[0], N_TOKENS, PATCH_DIM)

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = PolarShiftedPatches(name="polar_shifted_patches", dtype="float32")(image)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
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
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(n_outputs, activation=output_activation, dtype="float32", name="answers")(x)
    return keras.Model(image, out, name="polar_patch_encoder")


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

    keras.config.set_dtype_policy("mixed_bfloat16")
    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    def fit(x, y):
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))

    stop = threading.Event()
    threads = []
    try:
        rng = np.random.default_rng(0)
        order = rng.permutation(n)
        chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
        pending, nxt = deque(), 0
        while ctx.time_left() > stop_before and (pending or nxt < len(chunks)):
            while len(pending) < 24 and nxt < len(chunks):
                pending.append(pool.apply_async(_load_and_store, (chunks[nxt],)))
                nxt += 1
            rows, x = pending.popleft().get()
            if len(rows) == BATCH:
                fit(np.ascontiguousarray(augment(x, rng)), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=12)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    x = np.ascontiguousarray(augment(np.asarray(cache[rows]), r))
                    item = (x, targets[rows])
                    while not stop.is_set():
                        try:
                            ready.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            continue

            for s in range(SAMPLER_THREADS):
                t = threading.Thread(target=sampler, args=(1000 + s,), daemon=True)
                t.start()
                threads.append(t)
            while ctx.time_left() > stop_before:
                try:
                    x, y = ready.get(timeout=1.0)
                except queue.Empty:
                    continue
                fit(x, y)
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
        pool.terminate()
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
