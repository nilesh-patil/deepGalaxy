"""The best file (candidate d7eb6ceb3b44: uint8 view cache, bfloat16 mixed precision, uint8 batches, 8-view
test-time mean) with ONE change: how a galaxy becomes a sequence.

The network body, the answer (30 sigmoids, masked MSE), the cache pipeline, the precision, the optimiser and the
schedule are unchanged.

What changes: the pixels are resampled onto a log-polar grid centred on the galaxy instead of a square grid.
  * The image becomes a 128 x 128 x 3 uint8 array. Rows are 128 radii from about 0.1 to 64 half-resolution
    pixels, which is the same central 256 px disc as before. They are spaced as
    r(u) = 64 (exp(2u) - 1) / (exp(2) - 1), so the core gets many more rows than the outskirts. Columns are 128
    angles, 2.8 deg apart. The sampling is bilinear. Inner rows, where the angle step is at most 2 full-resolution
    pixels, are sampled from the full-resolution image. Outer rows are sampled from the 2x2 block-averaged
    image, which limits aliasing. The index and weight tables are fixed and computed once. The resampling runs
    with plain numpy in the loader processes, and the cache holds the polar arrays.
  * The same single patch projection cuts the array into an 8 x 8 grid of 16 x 16 patches: 8 radial bands x 8
    sectors of 45 deg. That is 64 tokens with learned positions, as before.
  * A rotation of the galaxy is a cyclic shift along the angle axis, and a mirror image reverses that axis. So
    the training augmentation is a random cyclic shift by any of the 128 angle steps plus a random reversal. That
    is a continuous rotation group (256 elements) instead of the 8 dihedral elements, and it is nearly free
    because it is two slice copies per image. Logarithmic spirals become straight lines in this grid. Edge-on
    disks become two blobs half a turn apart.
  * Test time: the mean over 8 views, the shifts by 0, 90, 180 and 270 deg, each with and without reversal.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file with log-polar tokens centred on the galaxy: 128 radii (log-like spacing, fine centre) x 128 angles cut into 8 radial bands x 8 sectors of 16x16 patches, so rotation is a cyclic shift and training uses random continuous rotations (any of 128 angle steps) and mirrors"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "the central 256 px disc resampled bilinearly onto a 128 radii x 128 angles log-polar grid centred on the image (r = 64 (exp(2u)-1)/(exp(2)-1) half-res px; inner rows from the full-res image, outer from the 2x2 average), RGB pixel/255, random cyclic angle shift and angle reversal in training, cut into 8x8 patches of 16x16 (8 radial bands x 8 sectors), linear embedding, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over 8 views of the log-polar image (cyclic shifts by 0/90/180/270 deg, each with and without angle reversal) are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

N_R = 128
N_T = 128
VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
R_MAX_HALF = 64.0
BETA = 2.0
FINE_STEP = 2.0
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

_U = (np.arange(N_R) + 0.5) / N_R
RADII_HALF = R_MAX_HALF * (np.exp(BETA * _U) - 1.0) / (np.exp(BETA) - 1.0)
THETA = 2.0 * np.pi * (np.arange(N_T) + 0.5) / N_T
N_FINE = int(np.sum(2.0 * RADII_HALF * 2.0 * np.pi / N_T <= FINE_STEP))
_TABLES = {}


def _bilinear_table(radii, size):
    """Flat indices (4, P) and weights (4, P, 1) for bilinear sampling of a size x size image at the given radii."""
    c = (size - 1) / 2.0
    y = c + radii[:, None] * np.sin(THETA)[None, :]
    x = c + radii[:, None] * np.cos(THETA)[None, :]
    y = np.clip(y, 0.0, size - 1.001)
    x = np.clip(x, 0.0, size - 1.001)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    fy = (y - y0).astype(np.float32)
    fx = (x - x0).astype(np.float32)
    idx = np.stack([y0 * size + x0, y0 * size + x0 + 1, (y0 + 1) * size + x0, (y0 + 1) * size + x0 + 1])
    w = np.stack([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx])
    return idx.reshape(4, -1), w.reshape(4, -1, 1)


def _table(kind, size):
    key = (kind, size)
    if key not in _TABLES:
        if kind == "fine":
            _TABLES[key] = _bilinear_table(2.0 * RADII_HALF[:N_FINE] * (size / 424.0), size)
        else:
            _TABLES[key] = _bilinear_table(RADII_HALF[N_FINE:] * (size / 212.0), size)
    return _TABLES[key]


def _sample(arr, kind):
    size = arr.shape[0]
    idx, w = _table(kind, size)
    flat = arr.reshape(-1, 3)
    out = flat[idx[0]].astype(np.float32) * w[0]
    for k in range(1, 4):
        out += flat[idx[k]].astype(np.float32) * w[k]
    return out


def view(img):
    """The log-polar view of one image as a (128 radii, 128 angles, 3) uint8 array."""
    full = np.asarray(img)[..., :3]
    half = np.asarray(img.reduce(2))[..., :3]
    parts = []
    if N_FINE > 0:
        parts.append(_sample(full, "fine").reshape(N_FINE, N_T, 3))
    if N_FINE < N_R:
        parts.append(_sample(half, "coarse").reshape(N_R - N_FINE, N_T, 3))
    v = np.concatenate(parts, axis=0)
    return np.clip(v + 0.5, 0, 255).astype(np.uint8)


def augment(x, rng):
    """A random cyclic angle shift (any of 128 steps) and a random angle reversal for every image of a batch."""
    b = len(x)
    shifts = rng.integers(0, N_T, size=b)
    flips = rng.integers(0, 2, size=b)
    out = np.empty_like(x)
    for i in range(b):
        v = x[i, :, ::-1] if flips[i] else x[i]
        k = int(shifts[i])
        out[i, :, :N_T - k] = v[:, k:]
        out[i, :, N_T - k:] = v[:, :k]
    return out


def test_views(base):
    """8 views of a (B, R, T, 3) batch: shifts by 0/90/180/270 deg, each with and without reversal."""
    views = []
    for flip in (False, True):
        v = base[:, :, ::-1] if flip else base
        for q in range(4):
            views.append(np.roll(v, q * (N_T // 4), axis=2))
    return np.ascontiguousarray(np.concatenate(views, axis=0))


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
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, N_R, N_T, 3))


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

    image = keras.Input((N_R, N_T, 3), dtype="uint8", name="polar_image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)
    x = layers.Reshape((GRID * GRID, WIDTH))(x)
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
    return keras.Model(image, out, name="log_polar_encoder")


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
    path = cache_path(n * N_R * N_T * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, N_R, N_T, 3))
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
        blank = np.zeros((N_R, N_T, 3), np.uint8)
        base = np.stack(base + [blank] * (PREDICT_BATCH - k_imgs))
        x = test_views(base)
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
