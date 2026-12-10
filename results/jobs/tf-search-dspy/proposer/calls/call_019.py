"""The best file (candidate 80cf30826068: shifted patch tokenisation, uint8 view cache, bfloat16 mixed precision,
uint8 batches, 8-view test-time mean) with ONE change: how a galaxy becomes a sequence. The square Cartesian
view is replaced by a log-polar view centred on the galaxy.

The network body, the answer (30 sigmoids, masked MSE), the cache pipeline, the bf16 recipe and the size of the
sequence (64 tokens) are unchanged. The shifted patch tokenisation is kept, but its shifts wrap around in angle.

What changes:
  * Each image is resampled on the CPU, once, into a 128 x 128 uint8 polar view. Rows are radius, columns are
    angle. The view uses bilinear interpolation from the full 424 px image. Radius runs from the centre out to
    150 px of the original image, a disc with about the area of the earlier 256 px square. The radius grows as
    r(u) = 150 (e^(2u) - 1) / (e^2 - 1), so the centre is sampled finely (about 0.4 px per row) and the
    outskirts coarsely (about 2.7 px per row). This is foveation at no cost in tokens.
  * An 8 x 8 grid of 16 px patches of this view gives 64 tokens: 8 radial bands x 8 sectors of 45 deg. Every
    token covers one annular sector of the galaxy.
  * A rotation of the galaxy is a cyclic shift of the columns, and a mirror flip reverses the columns. Training
    uses a random shift of 0..127 columns (any multiple of 2.8 deg) and a random flip, so the augmentation group
    has 256 elements instead of the 8 of the dihedral group. Every one is an exact copy with no interpolation.
    The test-time mean averages 4 rotations by 90 deg x flip, which are again 8 views.
  * In the shifted patch tokenisation, the angle shifts wrap around and the radius shifts fill with zeros.

Why this should help a transformer that is short of data and steps:
  * The augmentation is much richer and costs nothing.
  * Tokens line up with the structure of a centred galaxy. The bulge sits in the inner bands. An ellipse
    (how-rounded, disk-edge-on) becomes a 2-cycle wave in each band. A logarithmic spiral arm becomes a nearly
    straight slanted line, and its slope is the winding. The worst questions (spiral-winding, has-spiral-arms,
    spiral-arm-count) are about exactly that.

Expected speed cost: none per optimiser step (same 64 tokens, same 15-channel patches, same network). The
first-pass decode adds one bilinear gather of 16k points per image (about 1 ms). The sampler's per-image
column roll is a few memory copies.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file with log-polar tokens: a 128x128 (radius x angle) resampling of the central disc of radius 150 px cut into 8 radial bands x 8 sectors, so rotation is a cyclic shift and any rotation is free augmentation"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 300
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "the central disc of radius 150 px of the full image resampled bilinearly to a 128x128 polar view (rows: radius r=150(e^(2u)-1)/(e^2-1), columns: angle), random cyclic angle shift and flip in training, concatenated with 4 copies shifted 8 px diagonally (circular in angle, zero in radius, 15 channels), cut into 8 radial x 8 angular 16 px patches; each flattened 3840-number patch layer-normalised and linearly embedded, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over 8 views of the polar image (cyclic angle shifts by 0/90/180/270 deg x flip) are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

FULL = 424
CENTRE = (FULL - 1) / 2.0
R_MAX = 150.0
R_GROWTH = 2.0
VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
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


def polar_grid():
    """Flat indices of the 4 bilinear neighbours and their weights for every (radius, angle) sample."""
    u = (np.arange(VIEW) + 0.5) / VIEW
    r = R_MAX * (np.exp(R_GROWTH * u) - 1.0) / (np.exp(R_GROWTH) - 1.0)
    th = 2.0 * np.pi * (np.arange(VIEW) + 0.5) / VIEW
    ys = CENTRE + r[:, None] * np.sin(th)[None, :]
    xs = CENTRE + r[:, None] * np.cos(th)[None, :]
    ys = np.clip(ys, 0.0, FULL - 1.001)
    xs = np.clip(xs, 0.0, FULL - 1.001)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    fy = (ys - y0).astype(np.float32)[..., None]
    fx = (xs - x0).astype(np.float32)[..., None]
    idx = [y0 * FULL + x0, y0 * FULL + x0 + 1, (y0 + 1) * FULL + x0, (y0 + 1) * FULL + x0 + 1]
    w = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]
    return idx, w


def polar_view(img, grid):
    """One 424 px image -> (128, 128, 3) uint8 polar view (rows radius, columns angle)."""
    if img.size != (FULL, FULL):
        img = img.resize((FULL, FULL))
    a = np.asarray(img)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    a = a[..., :3].reshape(-1, 3)
    idx, w = grid
    out = a[idx[0]].astype(np.float32) * w[0]
    for k in range(1, 4):
        out += a[idx[k]].astype(np.float32) * w[k]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def polar_tta(v, k):
    """View k (0..7) of a (128, 128, 3) polar image: rotation by (k % 4) x 90 deg, then a flip if k >= 4."""
    v = np.roll(v, (k % 4) * (VIEW // 4), axis=1)
    if k >= 4:
        v = v[:, ::-1]
    return v


def polar_augment(x, rng):
    """A random cyclic angle shift (0..127 columns) and a random flip for every image of a (B, H, W, C) batch."""
    b = len(x)
    shifts = rng.integers(0, VIEW, size=b)
    flips = rng.integers(0, 2, size=b)
    out = np.empty_like(x)
    for i in range(b):
        v = x[i]
        if flips[i]:
            v = v[:, ::-1]
        s = int(shifts[i])
        out[i, :, :VIEW - s] = v[:, s:]
        if s:
            out[i, :, VIEW - s:] = v[:, :s]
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
_GRID = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE, _GRID
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, VIEW, VIEW, 3))
    _GRID = polar_grid()


def _load_and_store(rows):
    x = np.stack([polar_view(_SPLIT.image(int(i)), _GRID) for i in rows])
    _CACHE[rows] = x
    return rows, x


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class PolarShiftedPatches(layers.Layer):
        """Polar view + 4 diagonal half-patch shifts (circular in angle, zero in radius), cut into flattened
        16 px patches. No weights."""

        def call(self, image):
            s, v = SHIFT, VIEW
            p = ops.concatenate([image[:, :, v - s:, :], image, image[:, :, :s, :]], axis=2)
            p = ops.pad(p, [[0, 0], [s, s], [0, 0], [0, 0]])
            copies = [
                p[:, s:s + v, s:s + v, :],
                p[:, 0:v, 0:v, :],
                p[:, 0:v, 2 * s:2 * s + v, :],
                p[:, 2 * s:2 * s + v, 0:v, :],
                p[:, 2 * s:2 * s + v, 2 * s:2 * s + v, :],
            ]
            x = ops.concatenate(copies, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, 3 * N_COPIES))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, GRID * GRID, PATCH_DIM))

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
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
    grid = polar_grid()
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
                fit(polar_augment(x, rng), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=12)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    x = polar_augment(np.asarray(cache[rows]), r)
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
        base = [polar_view(im, grid) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([polar_tta(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
