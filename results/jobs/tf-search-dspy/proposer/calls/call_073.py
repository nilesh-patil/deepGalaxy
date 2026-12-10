"""The best file (candidate 80cf30826068: shifted patch tokenisation, bf16, uint8 batches, uint8 view cache,
8-view test-time mean) with ONE change: how a galaxy becomes a sequence. The Cartesian grid is replaced by a
polar grid centred on the galaxy.

The network body, the answer (30 sigmoids, masked MSE), the shifted-patch embedding (layer norm and one linear
map on flattened patches), the cache pipeline, the bf16 recipe and the schedule are unchanged.

Why: the galaxy is centred in every image and has no preferred orientation. On a Cartesian patch grid a
rotation moves content between tokens in a complicated way, so a transformer with no built-in image priors has
to learn every orientation of every shape separately. Dihedral augmentation covers only 8 of them. On a polar
grid (rows = radius, columns = angle) a rotation of the galaxy is a cyclic shift along the angle axis and a
mirror image is a reversal of it. The training views can then be rotated by any of 256 angles (1.4 deg steps)
for free, with no interpolation and no lost corners. Spiral structure also becomes simpler: a logarithmic arm
is a slanted stripe whose slope is the winding, the arm count is a periodicity along the angle, a bar is two
bright blobs 180 deg apart, and roundness and edge-on disks are modulations of the radial profile with angle.
Those are the worst-scored questions so far.

What changes:
  * the cache holds a (64 radii x 256 angles x 3) uint8 polar view per galaxy, bilinearly resampled on the
    CPU from the full-resolution 424 px image about its centre. The radius goes out to 128 px (the same
    central 256 px region as before), spaced as r = 128 * u^1.25, so about half the rings fall inside 55 px,
    where the galaxy's light is. The view has the same number of bytes as the 128 x 128 x 3 view.
  * shifted patch tokens on the polar view: the view concatenated with four copies shifted by half a patch
    along the diagonals (4 rings in radius with zero fill, 16 angle steps in angle with WRAP-AROUND, since
    the angle is periodic). This gives 15 channels, cut into an 8 x 8 grid of 8-ring x 32-angle patches, so
    every token is 8*32*15 = 3840 numbers. That is the same size as before, with the same layer norm, the
    same one linear map and learned positions. Still 64 tokens and a sequence of 64.
  * augmentation follows from the tokenisation: a random cyclic roll of 0..255 angle steps and a random
    reversal of the angle axis (a mirror image), done as one gather on the CPU.
  * at test: the mean over 8 views, rolled by 0, 32, ..., 224 angle steps (45 deg apart), every other one
    mirrored.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "polar tokenisation centred on the galaxy (64 radii x 256 angles, shifted patches with wrap-around in angle) so any rotation is a cyclic roll of the sequence: continuous rotation augmentation for free, spiral pitch and arm count become slopes and periodicities"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 256
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "the central disc of radius 128 px of the full-resolution image resampled bilinearly on a polar grid about the image centre (64 radii spaced r=128*u^1.25 x 256 angles, RGB, pixel/255); random cyclic roll along the angle (any rotation) and angle reversal (mirror) in training; concatenated with 4 copies shifted half a patch along the diagonals (4 radii zero-filled, 16 angles wrapped), cut into an 8x8 grid of 8-radius x 32-angle patches; each flattened 3840-number patch is layer-normalised and linearly embedded, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over 8 views of the polar sequence (cyclic rolls by 0,45,...,315 deg, every other one mirrored) are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

N_RADII = 64
N_ANGLES = 256
R_MAX = 128.0
RADIAL_POWER = 1.25
PATCH_R = 8
PATCH_T = 32
GRID_R = N_RADII // PATCH_R
GRID_T = N_ANGLES // PATCH_T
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

_POLAR = {}


def polar_grid(h, w):
    """Bilinear sampling indices and weights of the polar grid for an h x w image (memoised)."""
    key = (h, w)
    if key not in _POLAR:
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        u = (np.arange(N_RADII) + 0.5) / N_RADII
        r = R_MAX * u ** RADIAL_POWER
        t = 2.0 * np.pi * np.arange(N_ANGLES) / N_ANGLES
        y = cy + r[:, None] * np.sin(t)[None, :]
        x = cx + r[:, None] * np.cos(t)[None, :]
        y = np.clip(y, 0.0, h - 1.001)
        x = np.clip(x, 0.0, w - 1.001)
        y0 = np.floor(y).astype(np.int64)
        x0 = np.floor(x).astype(np.int64)
        wy = (y - y0).astype(np.float32)[..., None]
        wx = (x - x0).astype(np.float32)[..., None]
        _POLAR[key] = (y0, x0, wy, wx)
    return _POLAR[key]


def view(img):
    """The polar view of one image as a (64 radii, 256 angles, 3) uint8 array."""
    a = np.asarray(img)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    a = a[..., :3]
    y0, x0, wy, wx = polar_grid(a.shape[0], a.shape[1])
    top = a[y0, x0].astype(np.float32) * (1.0 - wx) + a[y0, x0 + 1].astype(np.float32) * wx
    bot = a[y0 + 1, x0].astype(np.float32) * (1.0 - wx) + a[y0 + 1, x0 + 1].astype(np.float32) * wx
    v = top * (1.0 - wy) + bot * wy
    return np.clip(v + 0.5, 0.0, 255.0).astype(np.uint8)


def rotate_flip(x, shifts, flips):
    """Roll each (R, T, C) polar view of a batch by shifts[i] angle steps, reversing the angle where flips[i]."""
    b = len(x)
    j = np.arange(N_ANGLES)
    fwd = (shifts[:, None] + j[None, :]) % N_ANGLES
    rev = (shifts[:, None] - j[None, :]) % N_ANGLES
    idx = np.where(flips[:, None], rev, fwd)
    return x[np.arange(b)[:, None, None], np.arange(N_RADII)[None, :, None], idx[:, None, :]]


def augment(x, rng):
    """A random rotation (any of 256 angles) and a random mirror for every polar view of a batch."""
    b = len(x)
    return rotate_flip(x, rng.integers(0, N_ANGLES, size=b), rng.random(b) < 0.5)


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
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, N_RADII, N_ANGLES, 3))


def _load_and_store(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return rows, x


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class PolarShiftedPatches(layers.Layer):
        """Polar view + 4 diagonal half-patch shifts (zero fill in radius, wrap-around in angle), cut into
        flattened 8 x 32 patches. No weights."""

        def call(self, image):
            sr, st, nr, nt = SHIFT_R, SHIFT_T, N_RADII, N_ANGLES
            x = ops.concatenate([image[:, :, nt - st:, :], image, image[:, :, :st, :]], axis=2)
            p = ops.pad(x, [[0, 0], [sr, sr], [0, 0], [0, 0]])
            copies = [
                p[:, sr:sr + nr, st:st + nt, :],
                p[:, 0:nr, 0:nt, :],
                p[:, 0:nr, 2 * st:2 * st + nt, :],
                p[:, 2 * sr:2 * sr + nr, 0:nt, :],
                p[:, 2 * sr:2 * sr + nr, 2 * st:2 * st + nt, :],
            ]
            x = ops.concatenate(copies, axis=-1)
            x = ops.reshape(x, (-1, GRID_R, PATCH_R, GRID_T, PATCH_T, 3 * N_COPIES))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, GRID_R * GRID_T, PATCH_DIM))

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((N_RADII, N_ANGLES, 3), dtype="uint8", name="polar_image")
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
    path = cache_path(n * N_RADII * N_ANGLES * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, N_RADII, N_ANGLES, 3))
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
        blank = np.zeros((N_RADII, N_ANGLES, 3), np.uint8)
        base = np.stack(base + [blank] * (PREDICT_BATCH - k_imgs))
        views = []
        for k in range(N_VIEWS):
            shifts = np.full(PREDICT_BATCH, k * (N_ANGLES // N_VIEWS), dtype=np.int64)
            flips = np.full(PREDICT_BATCH, k % 2 == 1)
            views.append(rotate_flip(base, shifts, flips))
        x = np.ascontiguousarray(np.concatenate(views, axis=0))
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
