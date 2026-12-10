"""The best file (2afd62221ffb: dihedral augmentation, decoded-once uint8 cache) with ONE change: how a
galaxy becomes a sequence.

The network width and depth, the answer (30 sigmoids, masked MSE), the augmentation, the recipe, the cache
and the 8-view test-time mean are unchanged.

Why: a transformer trained from random weights has no sense of locality. With hard 16 px patches, a feature
that lies across a patch border (a bar, the inner part of an arm, the edge of a bulge) is split between two
tokens. The network has to learn to join those tokens again through attention, from few images seen only a
few times. Shifted patch tokenisation (arXiv:2112.13492) gives each token its neighbourhood directly. The
image and four copies of it, moved by half a patch (8 px) along the four diagonals, are stacked as 15 bands.
That stack is then cut into the same 8 x 8 grid of 16 px patches. Each token is therefore a 16 x 16 x 15
patch that covers an overlapping 32 px area around its cell. It is still mapped to the model width by ONE
linear patch projection (Conv2D, kernel = stride = 16, valid, no activation). There are still 64 tokens.
The attention change of that paper is NOT made here.

How: the cache stores a 144 px centre view (the central 288 px of the original at half resolution). The extra
8 px on each side make the shifted copies real pixels, not padding. The dihedral transform is applied to the
whole 144 px view, which keeps the centre fixed. Inside the model, a parameter-free layer slices the centre
128 px and the four diagonally shifted 128 px windows out of it with plain array slicing, and stacks them
along the bands.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file with shifted patch tokens: the 128 px view and its four copies moved half a patch along the diagonals stacked as 15 bands, cut into the same 64 patches, one linear projection (each token sees an overlapping 32 px area)"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 144
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 288 px at half resolution (144 px, RGB, pixel/255), random dihedral transform in training; the central 128 px plus four copies shifted by 8 px along the diagonals stacked as 15 bands, cut into an 8x8 grid of 16 px patches (16x16x15 per token), one linear projection, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128                 # side of the region cut into patches
PATCH = 16
SHIFT = PATCH // 2         # half a patch
STORE = VIEW + 2 * SHIFT   # 144 px stored and fed to the model
GRID = VIEW // PATCH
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


def view(img):
    """The centre view of one 424 px image as a (144, 144, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - STORE) // 2
    return half[lo:lo + STORE, lo:lo + STORE, :3]


def dihedral(v, k):
    """Element k (0..7) of the dihedral group applied to the last three axes (H, W, C)."""
    v = np.rot90(v, k % 4, axes=(-3, -2))
    if k >= 4:
        v = np.flip(v, axis=-2)
    return v


def augment(x, rng):
    """A random dihedral element for every image of a (B, H, W, C) batch."""
    ks = rng.integers(0, N_VIEWS, size=len(x))
    out = np.empty_like(x)
    for k in range(N_VIEWS):
        sel = np.nonzero(ks == k)[0]
        if len(sel):
            out[sel] = dihedral(x[sel], k)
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


# --- loader processes (first pass only): decode, store into the shared cache file, return the views ---
_SPLIT = None
_CACHE = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, STORE, STORE, 3))


def _load_and_store(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return rows, x


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class ShiftedCopies(layers.Layer):
        """No weights: the central VIEW px and four copies moved by SHIFT px along the diagonals, as 15 bands."""

        OFFSETS = ((0, 0), (-SHIFT, -SHIFT), (-SHIFT, SHIFT), (SHIFT, -SHIFT), (SHIFT, SHIFT))

        def call(self, x):
            crops = []
            for dy, dx in self.OFFSETS:
                y0, x0 = SHIFT + dy, SHIFT + dx
                crops.append(x[:, y0:y0 + VIEW, x0:x0 + VIEW, :])
            return ops.concatenate(crops, axis=-1)

        def compute_output_shape(self, shape):
            return (shape[0], VIEW, VIEW, shape[3] * len(self.OFFSETS))

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((STORE, STORE, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedCopies(name="shifted_copies")(x)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, padding="valid", name="patch_projection")(x)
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
    out = layers.Dense(n_outputs, activation=output_activation, name="answers")(x)
    return keras.Model(image, out, name="shifted_patch_encoder")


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
    path = cache_path(n * STORE * STORE * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, STORE, STORE, 3))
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
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((STORE, STORE, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.float32)
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
