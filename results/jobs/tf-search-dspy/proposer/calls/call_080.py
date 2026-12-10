"""The best file (candidate 80cf30826068: shifted patch tokens, bf16, uint8 batches, uint8 view cache, 8-view
test-time mean) with ONE change: how a galaxy becomes a sequence. The Cartesian grid becomes a polar grid.

The network body, the answer (30 sigmoids, masked MSE), the cache pipeline, the bf16 recipe and the 8-view
test-time mean are unchanged. The shifted-patch idea is kept, but on the new grid.

Why: a galaxy has no preferred orientation. The best file only learns this from the 8 dihedral views (90 deg
steps). A transformer trained from nothing has no built-in rotation prior, and it is short of steps (the
training loss ends close to the validation MSE). In a polar image centred on the galaxy, a rotation by any angle
is a cyclic roll along the angle axis. That gives:
  * Continuous rotation augmentation for free: a random roll by any of 256 angle bins (1.4 deg steps) plus a
    mirror. It is a cheap numpy gather in the sampler threads, with no resampling per batch.
  * Tokens that line up with galaxy structure. A ring of tokens holds the bulge, the bar ends, or the arms at one
    radius. The radial profile (bulge size, roundness) runs along one axis, and the arm pitch (winding) becomes
    the slope of a stripe on the grid.

What changes:
  * View: the 212 px half-resolution image (2x2 block average, as before) is sampled bilinearly on a polar grid.
    The centre is the image centre. There are 64 radii, 1 half-res px apart, out to 64 half-res px, which is the
    circle inscribed in the old 128 px view. There are 256 angles. The result is a (64, 256, 3) uint8 array of
    exactly the old cache size (49152 bytes per galaxy). The sampling is done once per galaxy in the loader
    processes, during the first pass, and stored in the cache.
  * Augmentation: a random cyclic roll along the angle axis and a random mirror (reversed angle), instead of the
    dihedral group.
  * Patches: shifted patch tokens as in the best file. The polar image is stacked with 4 copies shifted by half a
    patch (8 bins) diagonally, for 15 channels. The radial shift fills with zeros at the ends; the angular shift
    wraps around (ops.roll), because angle is periodic. The stack is cut into 16 x 16 patches, giving 4 rings x
    16 sectors = 64 tokens of 3840 numbers each. Then LayerNorm, one Dense, and learned positions. The sequence
    is still 64 tokens.
  * Test: 8 views, rolls by 0 / 90 / 180 / 270 deg (64 bins) times the mirror. These are exactly the dihedral
    views of the best file, expressed on the polar grid.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file with a polar grid: the central view resampled to 64 radii x 256 angles around the galaxy centre, shifted patches on it (angle shifts wrap), random cyclic angle roll + mirror as rotation augmentation"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution resampled bilinearly to a polar image (64 radii x 256 angles, RGB); random angle roll and mirror in training; plus 4 half-patch shifts (angle wraps), cut into 4 rings x 16 sectors of 16x16 patches; LayerNorm + one Dense, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over 8 views (angle rolls by 0, 90, 180, 270 deg x mirror) are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
R_BINS = 64
A_BINS = 256
R_MAX = VIEW / 2.0
PATCH = 16
R_GRID = R_BINS // PATCH
A_GRID = A_BINS // PATCH
SHIFT = PATCH // 2
N_COPIES = 5
PATCH_DIM = PATCH * PATCH * 3 * N_COPIES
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

_TABLES = {}


def polar_table(h, w):
    """Bilinear gather indices and weights for the polar grid on an (h, w) half-resolution image."""
    key = (h, w)
    if key in _TABLES:
        return _TABLES[key]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = (np.arange(R_BINS, dtype=np.float64) + 0.5) * (R_MAX / R_BINS)
    t = 2.0 * np.pi * np.arange(A_BINS, dtype=np.float64) / A_BINS
    y = cy + r[:, None] * np.sin(t)[None, :]
    x = cx + r[:, None] * np.cos(t)[None, :]
    y0 = np.clip(np.floor(y), 0, h - 2).astype(np.int64)
    x0 = np.clip(np.floor(x), 0, w - 2).astype(np.int64)
    wy = np.clip(y - y0, 0.0, 1.0).astype(np.float32).reshape(-1, 1)
    wx = np.clip(x - x0, 0.0, 1.0).astype(np.float32).reshape(-1, 1)
    y0 = y0.reshape(-1)
    x0 = x0.reshape(-1)
    idx = [y0 * w + x0, y0 * w + x0 + 1, (y0 + 1) * w + x0, (y0 + 1) * w + x0 + 1]
    wts = [(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx]
    _TABLES[key] = (idx, wts)
    return idx, wts


def view(img):
    """One 424 px image as a (64 radii, 256 angles, 3) uint8 polar array of its half-resolution centre."""
    half = np.asarray(img.reduce(2), dtype=np.float32)[:, :, :3]
    h, w = half.shape[:2]
    idx, wts = polar_table(h, w)
    flat = half.reshape(-1, 3)
    out = flat[idx[0]] * wts[0] + flat[idx[1]] * wts[1] + flat[idx[2]] * wts[2] + flat[idx[3]] * wts[3]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8).reshape(R_BINS, A_BINS, 3)


def turn(v, k):
    """View k (0..7) of a (..., R, A, 3) polar array: a roll by k%4 quarter turns, mirrored for k >= 4."""
    v = np.roll(v, (A_BINS // 4) * (k % 4), axis=-2)
    if k >= 4:
        v = v[..., ::-1, :]
    return v


def augment(x, rng):
    """A random rotation (cyclic roll by any angle bin) and a random mirror for every polar image of a batch."""
    b = len(x)
    shift = rng.integers(0, A_BINS, size=b)
    mirror = rng.integers(0, 2, size=b).astype(bool)
    a = np.arange(A_BINS)
    idx = np.where(mirror[:, None], (shift[:, None] - a[None, :]) % A_BINS, (a[None, :] + shift[:, None]) % A_BINS)
    out = x[np.arange(b)[:, None], :, idx]
    return np.ascontiguousarray(out.transpose(0, 2, 1, 3))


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
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, R_BINS, A_BINS, 3))


def _load_and_store(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return rows, x


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class PolarShiftedPatches(layers.Layer):
        """Polar image + 4 diagonal half-patch shifts (radius zero filled, angle wrapped), cut into flat patches."""

        def call(self, image):
            s = SHIFT
            p = ops.pad(image, [[0, 0], [s, s], [0, 0], [0, 0]])
            copies = [image]
            for dr in (0, 2 * s):
                rr = p[:, dr:dr + R_BINS, :, :]
                for da in (s, -s):
                    copies.append(ops.roll(rr, da, axis=2))
            x = ops.concatenate(copies, axis=-1)
            x = ops.reshape(x, (-1, R_GRID, PATCH, A_GRID, PATCH, 3 * N_COPIES))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, R_GRID * A_GRID, PATCH_DIM))

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((R_BINS, A_BINS, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = PolarShiftedPatches(name="polar_shifted_patches")(x)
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
    path = cache_path(n * R_BINS * A_BINS * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, R_BINS, A_BINS, 3))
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
        blank = np.zeros((R_BINS, A_BINS, 3), np.uint8)
        base = np.stack(base + [blank] * (PREDICT_BATCH - k_imgs))
        x = np.ascontiguousarray(np.concatenate([turn(base, k) for k in range(N_VIEWS)], axis=0))
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
