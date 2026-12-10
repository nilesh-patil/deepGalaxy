"""The best file (candidate d7eb6ceb3b44: uint8 view cache, bfloat16 mixed precision, uint8 batches, dihedral
augmentation, 8-view test-time mean) with ONE change: how a galaxy becomes a sequence.

The network body (patch projection, learned positions, 6 pre-norm blocks of width 192, mean read-out), the
answer (30 sigmoids, masked MSE), the cache pipeline, the precision and the schedule are unchanged.

What changes: a polar grid centred on the galaxy replaces the Cartesian grid of the central 128 px.
  * From the half-resolution image (212 px, centre at pixel 105.5) the pixels are resampled bilinearly, with plain
    array operations on the CPU, onto a grid of 64 radii x 256 angles. This is a (64, 256, 3) uint8 array with
    the same number of samples as the 128 x 128 view, so it uses the same cache size.
  * The radii follow r = 8 sinh(u), with u equally spaced, out to a radius of 80 half-resolution px (the inner
    320 px circle of the original image). Near the centre this spacing is linear, and it is roughly
    logarithmic further out. The bulge is sampled finely and the disk is sampled roughly in log r. A
    logarithmic spiral becomes a straight line in (log r, angle), and its slope is the pitch angle, which
    should help spiral-winding, the worst question so far.
  * The same single Conv2D patch projection (stride = kernel = 16) cuts the polar array into 4 rings x 16
    sectors = 64 tokens. Each token covers 16 radial samples x 22.5 deg. The positions are learned as before.
  * A rotation of the galaxy is now a cyclic shift along the angle axis, and a mirror image is a reversal of
    that axis. The augmentation therefore becomes a random roll by 0..255 angle samples plus a random
    reversal. This is the same dihedral idea, carried out in the coordinates of the new sequence, and here it
    covers rotations in steps of 1.4 deg rather than 90 deg. At test the mean is taken over 8 views: rolls by
    0/90/180/270 deg, and their mirror images rolled 11.25 deg further, so that the patch borders differ.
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

IDEA = "the best file with polar tokens centred on the galaxy: 64 sinh-spaced radii x 256 angles out to 160 px radius, cut into 4 rings x 16 sectors of 16x16 samples, so rotation is a cyclic shift (random roll + reversal as augmentation)"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "half-resolution image resampled bilinearly onto a polar grid centred on the galaxy (64 radii r=8 sinh(u) out to 80 px, 256 angles; RGB uint8), randomly rolled along angle and reversed in training, cut into 4 rings x 16 sectors of 16x16 samples; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over 8 views of the polar sequence (rolls by 0/90/180/270 deg and their angle-reversed versions) are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

R_N = 64
T_N = 256
R0 = 8.0
R_MAX = 80.0
HALF = 212
PATCH = 16
N_TOKENS = (R_N // PATCH) * (T_N // PATCH)
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
TEST_VIEWS = [(0, False), (64, False), (128, False), (192, False), (8, True), (72, True), (136, True), (200, True)]
N_VIEWS = len(TEST_VIEWS)
WORKERS = 7
SAMPLER_THREADS = 5


def _polar_grid(size):
    c = (size - 1) / 2.0
    h = math.asinh(R_MAX / R0) / R_N
    radii = R0 * np.sinh((np.arange(R_N) + 0.5) * h)
    theta = 2.0 * np.pi * (np.arange(T_N) + 0.5) / T_N
    ys = c - radii[:, None] * np.sin(theta)[None, :]
    xs = c + radii[:, None] * np.cos(theta)[None, :]
    y0 = np.clip(np.floor(ys).astype(np.int64), 0, size - 2)
    x0 = np.clip(np.floor(xs).astype(np.int64), 0, size - 2)
    wy = np.clip(ys - y0, 0.0, 1.0).astype(np.float32)[..., None]
    wx = np.clip(xs - x0, 0.0, 1.0).astype(np.float32)[..., None]
    return y0, x0, wy, wx


_GRID = _polar_grid(HALF)


def view(img):
    """One 424 px image as a (64, 256, 3) uint8 polar array (radius, angle, band) centred on the galaxy."""
    half = np.asarray(img.reduce(2))[..., :3]
    grid = _GRID if half.shape[0] == HALF and half.shape[1] == HALF else _polar_grid(min(half.shape[:2]))
    y0, x0, wy, wx = grid
    f = half.astype(np.float32)
    out = (f[y0, x0] * (1 - wy) * (1 - wx) + f[y0, x0 + 1] * (1 - wy) * wx
           + f[y0 + 1, x0] * wy * (1 - wx) + f[y0 + 1, x0 + 1] * wy * wx)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def turn(v, shift, flip):
    """Rotate (cyclic shift along angle) and optionally mirror (reverse angle) one (R, T, C) polar array."""
    if flip:
        v = v[:, ::-1, :]
    return np.roll(v, shift, axis=1)


def augment(x, rng):
    """A random roll along the angle axis and a random reversal for every array of a (B, R, T, C) batch."""
    b = len(x)
    shifts = rng.integers(0, T_N, size=b)
    flips = rng.random(b) < 0.5
    base = np.arange(T_N)
    idx = np.where(flips[:, None], (T_N - 1 - base)[None, :], base[None, :])
    idx = (idx - shifts[:, None]) % T_N
    return np.take_along_axis(x, np.broadcast_to(idx[:, None, :, None], x.shape), axis=2)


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
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, R_N, T_N, 3))


def _load_and_store(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return rows, x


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

    image = keras.Input((R_N, T_N, 3), dtype="uint8", name="polar_image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)
    x = layers.Reshape((N_TOKENS, WIDTH))(x)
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
    path = cache_path(n * R_N * T_N * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, R_N, T_N, 3))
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
                fit(augment(x, rng), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=12)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    x = augment(np.asarray(cache[rows]), r)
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
        blank = np.zeros((R_N, T_N, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([turn(v, s, f) for (s, f) in TEST_VIEWS for v in base]))
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
