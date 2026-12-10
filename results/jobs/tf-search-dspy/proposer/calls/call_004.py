"""The best file (cached pipeline, dihedral augmentation, 8-view test mean) with ONE change: how a galaxy
becomes a sequence.

The network, the answer (30 sigmoids, masked MSE), the dihedral augmentation, the 8-view test-time mean and
the learning-rate schedule by time are those of candidate 2afd62221ffb. Its pipeline also carries over: the
first pass is decoded by loader processes and written into a uint8 memory-mapped cache, and later batches are
drawn from the cache by threads.

Why: the worst questions (spiral winding, arm count, bars, bulges) depend on fine detail at the core. The
128 px centre view at half resolution blurs that detail. Large galaxies also reach beyond its edge. The
foveated sequence of candidate 2a3af7b399f5 matched the best of its generation (0.1883 against 0.1879). It
did so while seeing only 58% as many images, because every image was decoded again on every pass. With the
decode paid once, it can get many more steps.

The sequence: 16 x 16 x 3 patches at three scales, all centred on the galaxy, that tile the central 384 px
without overlap:
  * outer ring: the central 384 px at quarter resolution (6 x 6 cells) minus its central 4 x 4: 20 tokens
  * middle ring: the central 256 px at half resolution (8 x 8 cells) minus its central 4 x 4: 48 tokens
  * core: the central 128 px at full resolution (8 x 8 cells): 64 tokens
132 tokens in all. One Dense layer maps every flattened patch to the model width, and a learned position
vector per token marks both place and scale.

The cache holds the 132 untransformed tokens of every image, 101 KB each and about 17.4 GB in all. A dihedral
transform of the image is applied directly to the tokens. It permutes the token positions within each scale
(the rings and the core map onto themselves, because the holes are centred). It also rotates or flips the
pixels inside every patch. This gives exactly the tokens of the transformed image. Training and prediction
use the same code path. Batches travel to the GPU as uint8 and are scaled to 0..1 inside the model.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file (cached pipeline) with foveated multi-scale tokens: central 128 px at full resolution, a ring at half and a ring at quarter resolution out to 384 px, 132 patch tokens of 16x16x3, dihedral transforms applied to the cached tokens"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 384
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "foveated 16 px patches tiling the central 384 px: 64 from the central 128 px at full resolution, 48 from a ring out to 256 px at half resolution, 20 from a ring out to 384 px at quarter resolution; one linear embedding, learned positions; random dihedral transform in training (decoded once into a uint8 token cache)"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 132 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 132
SEQUENCE_LENGTH = 132

PATCH = 16
PATCH_DIM = PATCH * PATCH * 3
N_TOKENS = 132
SCALES = ((6, 1, 5), (8, 2, 6), (8, 0, 0))   # (cells a side, hole from, hole to): quarter, half, full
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
SAMPLER_THREADS = 4


def _centre(a, side):
    lo = (a.shape[0] - side) // 2
    return a[lo:lo + side, lo:lo + side, :3]


def _keep(g, lo, hi):
    m = np.ones((g, g), bool)
    m[lo:hi, lo:hi] = False
    return m


def _cells(a):
    """(g*16, g*16, 3) -> (g, g, 16, 16, 3)."""
    g = a.shape[0] // PATCH
    return np.ascontiguousarray(a).reshape(g, PATCH, g, PATCH, 3).transpose(0, 2, 1, 3, 4)


def tokens(img):
    """(132, 16, 16, 3) uint8 tokens of the untransformed image: outer ring, middle ring, core."""
    full = _centre(np.asarray(img), 128)               # original px 148..276
    half = _centre(np.asarray(img.reduce(2)), 128)     # 212 px -> original px 84..340
    quarter = _centre(np.asarray(img.reduce(4)), 96)   # 106 px -> original px 20..404
    parts = [_cells(a)[_keep(g, lo, hi)] for a, (g, lo, hi) in zip((quarter, half, full), SCALES)]
    return np.concatenate(parts)


def _dihedral2(a, k):
    a = np.rot90(a, k % 4, axes=(0, 1))
    if k >= 4:
        a = a[:, ::-1]
    return a


def _perms():
    """For each dihedral element, the old token index that lands at each new token position."""
    perms = []
    for k in range(N_VIEWS):
        parts, off = [], 0
        for g, lo, hi in SCALES:
            keep = _keep(g, lo, hi)
            idx = np.full((g, g), -1, np.int64)
            c = int(keep.sum())
            idx[keep] = off + np.arange(c)
            parts.append(_dihedral2(idx, k)[keep])
            off += c
        p = np.concatenate(parts)
        assert (p >= 0).all() and len(p) == N_TOKENS
        perms.append(p)
    return perms


PERMS = _perms()


def transform(tok, k):
    """Dihedral element k of the image, applied to a (B, 132, 16, 16, 3) token batch."""
    t = tok[:, PERMS[k]]
    t = np.rot90(t, k % 4, axes=(2, 3))
    if k >= 4:
        t = t[:, :, :, ::-1]
    return t


def augment(x, rng):
    """A random dihedral element per image; returns (B, 132, 768) uint8."""
    ks = rng.integers(0, N_VIEWS, size=len(x))
    out = np.empty_like(x)
    for k in range(N_VIEWS):
        sel = np.nonzero(ks == k)[0]
        if len(sel):
            out[sel] = transform(x[sel], k)
    return out.reshape(len(x), N_TOKENS, PATCH_DIM)


def cache_path(nbytes):
    for d in (os.getcwd(), tempfile.gettempdir(), "/var/tmp"):
        try:
            if os.access(d, os.W_OK) and shutil.disk_usage(d).free > nbytes + (2 << 30):
                fd, path = tempfile.mkstemp(suffix=".tokens", dir=d)
                os.close(fd)
                return path
        except OSError:
            continue
    raise RuntimeError("no room for the token cache")


# --- loader processes (first pass only): decode, store into the shared cache file, return the tokens ---
_SPLIT = None
_CACHE = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, N_TOKENS, PATCH, PATCH, 3))


def _load_and_store(rows):
    x = np.stack([tokens(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return rows, x


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class ToUnit(layers.Layer):
        """uint8 pixels to float32 in 0..1."""

        def call(self, x):
            return ops.cast(x, "float32") / 255.0

    class AddPositions(layers.Layer):
        """One learned vector per token (position and scale), added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, t):
            return t + self.table

    patches = keras.Input((N_TOKENS, PATCH_DIM), dtype="uint8", name="patches")
    x = ToUnit(name="to_unit")(patches)
    x = layers.Dense(WIDTH, name="patch_projection")(x)   # one linear map of every flattened 16x16x3 patch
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
    return keras.Model(patches, out, name="foveated_encoder")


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
    shape = (n, N_TOKENS, PATCH, PATCH, 3)
    path = cache_path(n * N_TOKENS * PATCH_DIM)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=shape)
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
        # --- first pass: decode every image once, fill the cache, train on what arrives ---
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
                fit(augment(x, rng), targets[rows])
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
                    item = (augment(np.asarray(cache[rows]), r), targets[rows])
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
        k_imgs = len(images)
        base = np.zeros((PREDICT_BATCH, N_TOKENS, PATCH, PATCH, 3), np.uint8)
        for i, im in enumerate(images):
            base[i] = tokens(im)
        x = np.concatenate([transform(base, k) for k in range(N_VIEWS)]).reshape(-1, N_TOKENS, PATCH_DIM)
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
