"""The bf16 file (candidate d7eb6ceb3b44: uint8 view cache, bf16 mixed precision, uint8 batches cast in the
model, 5 sampler threads, 0.1838) with ONE change: how a galaxy becomes a sequence. The square centre crop is
replaced by a polar resampling centred on the galaxy.

The network, the answer (30 sigmoids, masked MSE), the cache pipeline, the precision, the schedule and the
number of test views are unchanged. The token count (64) and the cached bytes per galaxy (128 x 128 x 3) are
also unchanged.

Why: a galaxy has no preferred orientation. So far the transformer has only seen the 8 dihedral copies of each
view (the dihedral augmentation was the second-largest gain, 0.1931 -> 0.1879 with TTA). It has no locality
prior and has to learn every orientation of an arm, a bar or an edge-on disk separately. The worst questions
are all orientation-heavy: spiral-winding about 0.28, has-spiral-arms and spiral-arm-count about 0.21. On a
polar grid centred on the galaxy, a rotation by any angle becomes a cyclic roll along the angle axis, and a
mirror becomes a reversal of that axis. The augmentation then covers 128 rotations (steps of 2.8 deg) x mirror,
as a cheap numpy gather. Each radial row of tokens is also an annulus: the core (bulge, bar) and the disk
(arms) fall in different token rows, which is the structure the decision tree asks about. Arms become slanted
streaks whose slope is the winding.

What the sequence is:
  * The image reduced 2x (212 px, a 2x2 block average). It is sampled bilinearly at 128 radii, linear from
    0.3 to 80 half-res px (out to 160 px of the original image, a disc of diameter 160 px in the pixels the
    model sees, hence INPUT_PX = 160), and at 512 angles. Every 4 consecutive angles are averaged, which
    anti-aliases the outskirts and gives 128 angle columns. The result is a (128 radius, 128 angle, 3) uint8
    array. The tables are computed once per process. The resampling is done in the loader processes and
    cached like the square views were.
  * Cut into an 8 x 8 grid of 16 x 16 patches (16 radial samples x 16 angle samples), ONE linear projection
    (the stride = kernel Conv2D), learned positions, the same 6 pre-norm blocks, mean over tokens, 30 sigmoids.
  * Training: every image is rolled by a random 0..127 angle columns and mirrored with probability 0.5.
  * Test: the mean over 8 views (rolls of 0, 90, 180, 270 deg, each with and without the mirror).
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "polar tokenisation: the galaxy resampled on a 128 radius x 128 angle grid about its centre, so a rotation is a cyclic roll along the angle axis; random roll + mirror in training, 8 views at test"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "half-res image sampled on a polar grid (128 radii out to 80 px x 128 angles, 4x angular anti-aliasing), random angle roll and mirror in training; 8x8 grid of 16x16 polar patches, linear embedding, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over 8 polar views (angle rolls of 0/90/180/270 deg, each with and without mirror) are the 30 vote fractions; nothing renormalised"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

N_RAD = 128
N_ANG = 128
SUPER = 4
R_MAX = 80.0
PATCH = 16
GRID_R = N_RAD // PATCH
GRID_A = N_ANG // PATCH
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


def _tables(h, w):
    """Flat bilinear indices and their factors for the polar grid of an h x w image (computed once)."""
    key = (h, w)
    if key not in _TABLES:
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        r = (np.arange(N_RAD) + 0.5) * R_MAX / N_RAD
        th = 2.0 * np.pi * (np.arange(N_ANG * SUPER) + 0.5) / (N_ANG * SUPER)
        y = cy + r[:, None] * np.sin(th)[None, :]
        x = cx + r[:, None] * np.cos(th)[None, :]
        y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 2)
        x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 2)
        fy = np.clip(y - y0, 0.0, 1.0).astype(np.float32).ravel()[:, None]
        fx = np.clip(x - x0, 0.0, 1.0).astype(np.float32).ravel()[:, None]
        base = (y0 * w + x0).ravel()
        idx = (base, base + 1, base + w, base + w + 1)
        wts = ((1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx)
        _TABLES[key] = (idx, wts)
    return _TABLES[key]


def polar_view(img):
    """One 424 px image -> (128 radius, 128 angle, 3) uint8 polar view centred on the image centre."""
    a = np.asarray(img.reduce(2))
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    a = a[..., :3]
    h, w = a.shape[:2]
    idx, wts = _tables(h, w)
    flat = a.reshape(-1, 3)
    v = (flat[idx[0]] * wts[0] + flat[idx[1]] * wts[1] + flat[idx[2]] * wts[2] + flat[idx[3]] * wts[3])
    v = v.reshape(N_RAD, N_ANG, SUPER, 3).mean(axis=2)
    return np.clip(v + 0.5, 0, 255).astype(np.uint8)


def augment(x, rng):
    """A random cyclic roll along the angle axis and a random mirror for every polar view of a (B, R, A, C) batch."""
    b = len(x)
    s = rng.integers(0, N_ANG, size=b)
    f = rng.random(b) < 0.5
    cols = (np.arange(N_ANG)[None, :] + s[:, None]) % N_ANG
    cols = np.where(f[:, None], N_ANG - 1 - cols, cols)
    return np.take_along_axis(x, cols[:, None, :, None], axis=2)


def test_view(v, k):
    """View k (0..7): roll by (k % 4) quarter turns, mirrored if k >= 4."""
    cols = (np.arange(N_ANG) + (k % 4) * (N_ANG // 4)) % N_ANG
    if k >= 4:
        cols = N_ANG - 1 - cols
    return v[:, cols]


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
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, N_RAD, N_ANG, 3))


def _load_and_store(rows):
    x = np.stack([polar_view(_SPLIT.image(int(i))) for i in rows])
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

    image = keras.Input((N_RAD, N_ANG, 3), dtype="uint8", name="polar_image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)
    x = layers.Reshape((GRID_R * GRID_A, WIDTH))(x)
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
    path = cache_path(n * N_RAD * N_ANG * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, N_RAD, N_ANG, 3))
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
        base = [polar_view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((N_RAD, N_ANG, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([test_view(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
