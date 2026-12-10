"""The best file (candidate 2afd62221ffb: dihedral augmentation, decode-once cache) with ONE change: how a
galaxy becomes a sequence.

The network, the answer (30 sigmoids, masked MSE), the dihedral augmentation, the recipe (AdamW, warm-up and
cosine by time, batch 128, float32), the decode-once cache and the 8-view test-time mean are those of the best
file.

Why: the best file sees only the central 256 px at half resolution. That loses the fine structure at the
core, where bars, bulges and the inner arms are. The worst questions (spiral-winding, bulge-shape,
has-spiral-arms, spiral-arm-count) are about exactly that structure. It also loses the outskirts of large
galaxies. An earlier foveated tokenisation (candidate 2a3af7b399f5) reached 0.1883 after seeing only 1.79M
images. The dihedral baseline reached 0.1879 after 3.1M images. So per image seen, the foveated tokens taught
more. That run was held back by decoding every full-resolution jpeg every time. With the decode-once cache,
that bottleneck goes away.

The sequence: a foveated set of 16 x 16 x 3 patches at three scales, all centred on the galaxy, tiling the
central 384 px without overlap:
  * core: the central 128 px at full resolution, an 8 x 8 grid: 64 tokens
  * middle ring: the central 256 px at half resolution (8 x 8 grid) minus its central 4 x 4 cells: 48 tokens
  * outer ring: the central 384 px at quarter resolution (6 x 6 grid) minus its central 4 x 4 cells: 20 tokens
132 tokens, outer ring first, core last. ONE linear map (a Dense layer on the flattened 768-number patches)
takes each token to the model width. A learned position vector per token encodes both place and scale.

The cache: in the first pass, the loader processes decode each image once and cut its 132 tokens in the
canonical orientation. They write those as uint8 into a memory-mapped file (about 17 GB, held in the page
cache). The dihedral group maps each centred ring onto itself, so every dihedral view of the tokens is a
fixed permutation of the 132 x 768 numbers of the canonical view. The 8 permutations are worked out once
by pushing pixel ids through the same cutting code. After the first pass, batches are drawn at random from
the cache and get a random dihedral element by a single gather per element.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file (decode-once cache) with foveated multi-scale tokens: central 128 px at full resolution, a ring at half and a ring at quarter resolution out to 384 px, 132 patch tokens of 16x16x3, cached as tokens so the extra resolution does not cost decode throughput"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 384
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "foveated 16 px patches tiling the central 384 px: 64 from the central 128 px at full resolution, 48 from a ring out to 256 px at half resolution, 20 from a ring out to 384 px at quarter resolution; one linear embedding, learned positions; random dihedral transform in training (as a permutation of the cached canonical tokens)"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 132 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 132
SEQUENCE_LENGTH = 132

PATCH = 16
PATCH_DIM = PATCH * PATCH * 3
N_TOKENS = 132
TOKEN_BYTES = N_TOKENS * PATCH_DIM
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


def _centre(a, side):
    lo = (a.shape[0] - side) // 2
    return a[lo:lo + side, lo:lo + side, :3]


def scales(img):
    """The three centred views of one 424 px image: full-res 128 px, half-res 128 px, quarter-res 96 px."""
    full = _centre(np.asarray(img), 128)               # original px 148..276
    half = _centre(np.asarray(img.reduce(2)), 128)     # 212 px -> original px 84..340
    quarter = _centre(np.asarray(img.reduce(4)), 96)   # 106 px -> original px 20..404
    return full, half, quarter


def dihedral(v, k):
    v = np.rot90(v, k % 4, axes=(0, 1))
    if k >= 4:
        v = v[:, ::-1]
    return v


def _grid(a):
    g = a.shape[0] // PATCH
    return np.ascontiguousarray(a).reshape(g, PATCH, g, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(g, g, PATCH_DIM)


def _ring(a, lo, hi):
    p = _grid(a)
    keep = np.ones(p.shape[:2], bool)
    keep[lo:hi, lo:hi] = False
    return p[keep]


def tokens(sc, k):
    """(132, 768) tokens of the dihedral view k of the three scales."""
    full, half, quarter = (dihedral(s, k) for s in sc)
    return np.concatenate([_ring(quarter, 1, 5), _ring(half, 2, 6), _grid(full).reshape(-1, PATCH_DIM)])


def dihedral_perms():
    """(8, 132*768) indices: tokens(sc, k).ravel() == tokens(sc, 0).ravel()[perm[k]] for any image."""
    sizes = (128 * 128 * 3, 128 * 128 * 3, 96 * 96 * 3)
    ids = np.arange(sum(sizes), dtype=np.int64)
    full = ids[:sizes[0]].reshape(128, 128, 3)
    half = ids[sizes[0]:sizes[0] + sizes[1]].reshape(128, 128, 3)
    quarter = ids[sizes[0] + sizes[1]:].reshape(96, 96, 3)
    sc = (full, half, quarter)
    t0 = tokens(sc, 0).ravel()
    inv = np.full(ids.size, -1, np.int64)
    inv[t0] = np.arange(t0.size)
    perms = np.stack([inv[tokens(sc, k).ravel()] for k in range(N_VIEWS)])
    assert (perms >= 0).all()
    return perms.astype(np.intp)


def augment(x, rng, perms):
    """A random dihedral element for every image of a (B, 132, 768) batch of canonical tokens."""
    b = len(x)
    flat = x.reshape(b, -1)
    ks = rng.integers(0, N_VIEWS, size=b)
    out = np.empty_like(flat)
    for k in range(N_VIEWS):
        sel = np.nonzero(ks == k)[0]
        if len(sel):
            out[sel] = np.take(flat[sel], perms[k], axis=1)
    return out.reshape(x.shape)


def cache_path(nbytes):
    """A new file in the first writable place with room for the cache."""
    for d in (os.getcwd(), tempfile.gettempdir(), "/var/tmp"):
        try:
            if os.access(d, os.W_OK) and shutil.disk_usage(d).free > nbytes + (2 << 30):
                fd, path = tempfile.mkstemp(suffix=".tokens", dir=d)
                os.close(fd)
                return path
        except OSError:
            continue
    raise RuntimeError("no room for the token cache")


# --- loader processes (first pass only): decode, cut canonical tokens, store them, return an augmented copy ---
_SPLIT = None
_CACHE = None
_PERMS = None
_RNG = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE, _PERMS, _RNG
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, N_TOKENS, PATCH_DIM))
    _PERMS = dihedral_perms()
    _RNG = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))


def _load_and_store(rows):
    x = np.stack([tokens(scales(_SPLIT.image(int(i))), 0) for i in rows])
    _CACHE[rows] = x
    return rows, augment(x, _RNG, _PERMS)


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers

    class AddPositions(layers.Layer):
        """One learned vector per token (position and scale), added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    patches = keras.Input((N_TOKENS, PATCH_DIM), name="patches")
    x = layers.Rescaling(1.0 / 255.0)(patches)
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
    perms = dihedral_perms()
    path = cache_path(n * TOKEN_BYTES)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, N_TOKENS, PATCH_DIM))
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
                fit(x.astype(np.float32), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        # --- after that: random batches from the cache, a random dihedral permutation each, prepared by threads ---
        if first_pass_done and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=8)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    x = augment(np.asarray(cache[rows]), r, perms).astype(np.float32)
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
        k_imgs = len(images)
        x = np.zeros((N_VIEWS, PREDICT_BATCH, N_TOKENS, PATCH_DIM), np.float32)
        for i, im in enumerate(images):
            sc = scales(im)
            for k in range(N_VIEWS):
                x[k, i] = tokens(sc, k)
        out = np.asarray(model.predict_on_batch(x.reshape(-1, N_TOKENS, PATCH_DIM)), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
