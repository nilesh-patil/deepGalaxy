"""The best file (2afd62221ffb: dihedral augmentation, uint8 memmap cache, 8-view test-time mean) with ONE change:
how a galaxy becomes a sequence.

The network, the answer (30 sigmoids, masked MSE), the recipe, the cache machinery and the time-based schedule are
those of 2afd62221ffb. The cache holds the same number of bytes per image as before (64 x 256 x 3 = 128 x 128 x 3).

What changes: the image is no longer a square grid. The full-resolution 424 px image is resampled bilinearly onto
a polar grid centred on the galaxy (pixel 211.5, 211.5). The grid has 64 radii x 256 angles, out to a radius of
128 px, so it covers the same central 256 px disc as the old view. The radii follow r = 128 * u^1.5 with
u = (i + 0.5) / 64, which samples more densely near the core. There the spacing is below 1 px, about full
resolution, where bars, bulges and inner arms are. At the edge the spacing is about 3 px, both radially
and along the circle, roughly half resolution. This is foveation at no extra token cost; the earlier
foveated file lost because it needed 132 tokens.

The polar image (64 x 256 x 3) is cut by the single patch projection (kernel = stride = 16) into 4 radial x 16
angular patches: 64 tokens, learned positions, as before.

Why: a galaxy has no preferred orientation. In this frame a rotation of the galaxy is a cyclic shift of the
angle axis, and a mirror flip is a reversal of it. Training therefore uses a random cyclic shift by any of
the 256 angles (rotations in steps of 1.4 degrees, not only 90) and a random flip. Both are exact pixel
permutations of the cached polar image, cheap gathers in the sampler threads. A shift by 16 angles
(22.5 degrees) moves the tokens one place along each ring. The test-time mean is over the 8 views given by
shifts of 0/64/128/192 angles (exact 90 degree rotations) times the flip, which is the dihedral group as before.

The polar resampling is done once per image in the loader processes during the first pass, using
precomputed flat gather indices into the decoded image and bilinear weights. Plain array operations, no
trained layer.
"""

import functools
import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file with a polar tokenisation: the central 256 px disc resampled onto 64 radii (denser near the centre) x 256 angles, so a rotation is a cyclic shift along the angle axis; training uses any of 256 rotations plus a flip"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 256
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "full-res image bilinearly resampled on a polar grid centred on the galaxy: 64 radii out to 128 px (r ~ u^1.5, finer at the core) x 256 angles, RGB; cut into 4 radial x 16 angular 16x16 patches, one linear embedding, learned positions; training: random cyclic angle shift and flip"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over 8 views (angle shifts of 0/90/180/270 deg x flip of the polar image) are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

RINGS = 64            # radial samples
ANGLES = 256          # angular samples
R_MAX = 128.0         # outer radius in original pixels
RADIAL_POWER = 1.5    # r = R_MAX * u^p: denser sampling near the centre
PATCH = 16
GRID_R = RINGS // PATCH    # 4
GRID_A = ANGLES // PATCH   # 16
N_TOKENS = GRID_R * GRID_A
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
SAMPLER_THREADS = 3


@functools.lru_cache(maxsize=4)
def _coords(h, w):
    """Flat gather indices of the 4 bilinear neighbours and their weights for an h x w image."""
    u = (np.arange(RINGS, dtype=np.float64) + 0.5) / RINGS
    r = R_MAX * u ** RADIAL_POWER
    theta = 2.0 * np.pi * (np.arange(ANGLES, dtype=np.float64) + 0.5) / ANGLES
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    ys = cy - r[:, None] * np.sin(theta)[None, :]
    xs = cx + r[:, None] * np.cos(theta)[None, :]
    ys = np.clip(ys, 0.0, h - 1.001).ravel()
    xs = np.clip(xs, 0.0, w - 1.001).ravel()
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    wy = (ys - y0).astype(np.float32)[:, None]
    wx = (xs - x0).astype(np.float32)[:, None]
    base = y0 * w + x0
    idx = np.concatenate([base, base + 1, base + w, base + w + 1])
    weights = np.concatenate([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx])   # (4N, 1)
    return idx, weights


def polar(img):
    """The polar view of one image as a (64, 256, 3) uint8 array (rows: radius, columns: angle)."""
    a = np.asarray(img)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    a = a[..., :3]
    h, w = a.shape[:2]
    idx, weights = _coords(h, w)
    g = a.reshape(-1, 3)[idx].astype(np.float32) * weights
    m = RINGS * ANGLES
    out = g[:m] + g[m:2 * m] + g[2 * m:3 * m] + g[3 * m:]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8).reshape(RINGS, ANGLES, 3)


def angle_index(shift, flip):
    """Column order of the polar image for a rotation by ``shift`` angles, optionally mirrored first."""
    j = np.arange(ANGLES)
    return (shift + (ANGLES - 1 - j if flip else j)) % ANGLES


def view_k(x, k):
    """Element k (0..7) of the dihedral group on a (..., RINGS, ANGLES, 3) polar array: 90 deg steps x flip."""
    return np.take(x, angle_index((k % 4) * (ANGLES // 4), k >= 4), axis=-2)


def augment(x, rng):
    """A random rotation (any of 256 angle shifts) and a random flip for every image of a (B, R, A, 3) batch."""
    b = len(x)
    s = rng.integers(0, ANGLES, size=b)[:, None]
    f = rng.integers(0, 2, size=b).astype(bool)[:, None]
    j = np.arange(ANGLES)[None, :]
    idx = np.where(f, s + (ANGLES - 1 - j), s + j) % ANGLES
    return np.take_along_axis(x, idx[:, None, :, None], axis=2)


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


# --- loader processes (first pass only): decode, resample to polar, store into the shared cache file ---
_SPLIT = None
_CACHE = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, RINGS, ANGLES, 3))


def _load_and_store(rows):
    x = np.stack([polar(_SPLIT.image(int(i))) for i in rows])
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

    image = keras.Input((RINGS, ANGLES, 3), name="polar_image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)   # (4, 16, WIDTH)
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
    out = layers.Dense(n_outputs, activation=output_activation, name="answers")(x)
    return keras.Model(image, out, name="polar_encoder")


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
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    path = cache_path(n * RINGS * ANGLES * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, RINGS, ANGLES, 3))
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
        # --- first pass: decode and resample every image once, fill the cache, train on what arrives ---
        rng = np.random.default_rng(0)
        order = rng.permutation(n)
        chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
        pending, nxt = deque(), 0
        while ctx.time_left() > stop_before and (pending or nxt < len(chunks)):
            while len(pending) < 24 and nxt < len(chunks):
                pending.append(pool.apply_async(_load_and_store, (chunks[nxt],)))
                nxt += 1
            rows, x = pending.popleft().get()
            if len(rows) == BATCH:   # the short remainder is only cached, so one input shape is compiled
                fit(augment(x, rng).astype(np.float32), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        # --- after that: random batches from the cache, prepared by threads ---
        if first_pass_done and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=8)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    x = augment(np.asarray(cache[rows]), r).astype(np.float32)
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
        base = [polar(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((RINGS, ANGLES, 3), np.uint8)
        base = np.stack(base + [blank] * (PREDICT_BATCH - k_imgs))
        x = np.concatenate([view_k(base, k) for k in range(N_VIEWS)]).astype(np.float32)
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
