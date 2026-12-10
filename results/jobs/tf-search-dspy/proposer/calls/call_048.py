"""The best file whose source is available (2afd62221ffb: memmap cache filled during the first pass, dihedral
augmentation, 8-view test-time mean) with ONE change: how a galaxy becomes a sequence.

The network, the answer (30 sigmoids, masked MSE), the cache machinery, the sampler threads, the recipe and the
time-based schedule are unchanged.

Why: a galaxy has no preferred orientation, and the dihedral augmentation (8 exact rot90/flip copies) was the
clearest single gain so far. That suggests that rotation is something this transformer, with no built-in
geometric prior, must learn from examples. With a square grid only rotations by 90 degrees are exact pixel
permutations. Arbitrary rotations need interpolation of every image, every time.

What changes: the image is resampled ONCE onto a polar grid centred on the galaxy. Each image is decoded and
reduced 2x2 (212 px). It is then sampled bilinearly at 64 radii (linear, out to 64 half-resolution px, which is
128 px of the original) times 256 angles. That gives a (64, 256, 3) uint8 array, the same number of bytes as the
old 128 px view, which is what the memmap cache now holds. It is cut into a 4 x 16 grid of 16 x 16 patches with
the same single linear patch projection (Conv2D, kernel = stride = 16): 64 tokens, learned positions, as before.
Each token is an annulus sector.

In this grid a rotation of the galaxy by 2*pi*s/256 is a cyclic shift of the angle axis by s samples, and a
mirror is a reversal of that axis. Training therefore draws, per image, one of 256 rotations times a mirror,
with plain array slicing and no interpolation, as the counterpart of the dihedral transform. At test the
prediction is the mean over 16 views: 8 rotations by multiples of 45 degrees, with and without mirroring.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "polar tokens: the galaxy resampled once onto a 64 radius x 256 angle grid around its centre, 4x16 patches; rotation becomes a cyclic shift, so training uses 256 exact rotations x mirror"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "half-resolution image sampled bilinearly on a polar grid (64 radii out to 128 px of the original x 256 angles, RGB), cut into 4x16 patches of 16x16; one token per patch, learned positions; random cyclic angle shift and mirror in training"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over 16 views (8 rotations by 45 deg as cyclic angle shifts, with and without mirroring) are the 30 vote fractions; nothing is renormalised"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

N_R = 64               # radial samples
N_THETA = 256          # angular samples
R_MAX = 64.0           # outer radius in half-resolution pixels (128 px of the original)
HALF_SIDE = 212        # side of the 2x2-reduced image
PATCH = 16
GRID_R = N_R // PATCH          # 4
GRID_T = N_THETA // PATCH      # 16
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
TTA_SHIFTS = tuple(range(0, N_THETA, N_THETA // 8))
WORKERS = 7
SAMPLER_THREADS = 3


def _polar_table(side):
    """Bilinear sampling indices and weights of the polar grid on a (side, side) image."""
    c = (side - 1) / 2.0
    r = R_MAX * (np.arange(N_R) + 0.5) / N_R
    t = 2.0 * np.pi * np.arange(N_THETA) / N_THETA
    y = c + r[:, None] * np.sin(t)[None, :]
    x = c + r[:, None] * np.cos(t)[None, :]
    y = np.clip(y, 0.0, side - 1.001)
    x = np.clip(x, 0.0, side - 1.001)
    i0 = np.floor(y).astype(np.int64)
    j0 = np.floor(x).astype(np.int64)
    wy = (y - i0).astype(np.float32)[..., None]
    wx = (x - j0).astype(np.float32)[..., None]
    return i0, j0, wy, wx


_TABLES = {}


def polar(img):
    """The polar view of one 424 px image as a (64, 256, 3) uint8 array (radius x angle x band)."""
    a = np.asarray(img.reduce(2), dtype=np.float32)[..., :3]
    side = a.shape[0]
    if side not in _TABLES:
        _TABLES[side] = _polar_table(side)
    i0, j0, wy, wx = _TABLES[side]
    i1, j1 = i0 + 1, j0 + 1
    out = (a[i0, j0] * (1.0 - wy) * (1.0 - wx) + a[i0, j1] * (1.0 - wy) * wx
           + a[i1, j0] * wy * (1.0 - wx) + a[i1, j1] * wy * wx)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def turn(v, s, mirror):
    """A (64, 256, 3) polar view rotated by s angle samples, mirrored first if asked."""
    src = v[:, ::-1] if mirror else v
    return np.roll(src, -int(s), axis=1)


def augment(x, rng):
    """A random rotation (cyclic angle shift) and a random mirror for every view of a (B, 64, 256, 3) batch."""
    b_n = len(x)
    shifts = rng.integers(0, N_THETA, size=b_n)
    mirrors = rng.random(b_n) < 0.5
    out = np.empty_like(x)
    for b in range(b_n):
        src = x[b, :, ::-1] if mirrors[b] else x[b]
        s = int(shifts[b])
        out[b, :, :N_THETA - s] = src[:, s:]
        out[b, :, N_THETA - s:] = src[:, :s]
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


# --- loader processes (first pass only): decode, resample, store into the shared cache file, return the views ---
_SPLIT = None
_CACHE = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, N_R, N_THETA, 3))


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

    image = keras.Input((N_R, N_THETA, 3), name="polar_view")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, padding="valid", name="patch_projection")(x)
    x = layers.Reshape((GRID_R * GRID_T, WIDTH))(x)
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
    path = cache_path(n * N_R * N_THETA * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, N_R, N_THETA, 3))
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

    views = [(s, m) for m in (False, True) for s in TTA_SHIFTS]

    def predict(images):
        base = [polar(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((N_R, N_THETA, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.stack([turn(v, s, m) for s, m in views for v in base]).astype(np.float32)
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(len(views), PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
