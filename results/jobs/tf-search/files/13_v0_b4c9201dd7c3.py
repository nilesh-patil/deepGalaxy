"""The best file (candidate d7eb6ceb3b44) with ONE change: an auxiliary objective trained jointly with the main
loss.

The sequence, the network body, the answer (30 sigmoids, masked MSE), the augmentation, the cache pipeline, the
bf16 recipe and the test-time mean are unchanged.

Why: the earlier masked-patch auxiliary (candidate 28d3af20989c) cost 0.0025 RMSE. In that file half of every
batch showed the label head corrupted images, and a pixel head on every token pulled the token features toward
local texture. Here nothing is masked and nothing is added to the sequence. The labels are 30 noisy numbers per
image. The pooled vector that the answer head reads must already describe the galaxy's extent, ellipticity,
orientation and light profile, which is what how-rounded, disk-edge-on and smooth-or-featured depend on. A dense,
noise-free target that asks for exactly that should shape the summary early in training, when the labels alone
give the least signal.

What changes: a second linear head maps the same pooled vector (mean of the 64 output tokens) to a 16 x 16 x 3
thumbnail of the (augmented) 128 px input view, made on the CPU by 8 x 8 block averaging and normalised by one
global mean and standard deviation measured on the first batch. Loss = masked MSE on the fractions + 0.05 x MSE
of the thumbnail. Extra cost: one 192 x 768 Dense layer. At test only the answers are used.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file plus joint reconstruction of a 16x16 thumbnail of the whole view from the pooled token by a linear head (aux weight 0.05); no masking, no extra tokens, so the summary vector must encode global shape"
CATEGORY = "auxiliary objective"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "masked MSE on the vote fractions of asked questions + 0.05 x MSE of a globally normalised 16x16x3 thumbnail of the input view reconstructed from the pooled token"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly rotated by a multiple of 90 deg and mirrored in training, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs read from the mean of the 64 output tokens, masked MSE against the vote fractions; jointly a linear head on the same mean token reconstructs an 8x8-block-averaged 16x16x3 thumbnail of the view"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; the thumbnail output is unused"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
THUMB = 16
BLOCK = VIEW // THUMB
THUMB_DIM = THUMB * THUMB * 3
AUX_WEIGHT = 0.05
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


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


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


def thumbnail(x_u8):
    """(B, 128, 128, 3) uint8 -> (B, 768) float32 block means in 0..1."""
    b = len(x_u8)
    t = x_u8.reshape(b, THUMB, BLOCK, THUMB, BLOCK, 3).mean(axis=(2, 4), dtype=np.float32) * (1.0 / 255.0)
    return t.reshape(b, THUMB_DIM)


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
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, VIEW, VIEW, 3))


def _load_and_store(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return rows, x


def build_model():
    import keras
    from keras import layers

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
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
    pooled = layers.GlobalAveragePooling1D()(x)
    answers = layers.Dense(30, activation="sigmoid", dtype="float32", name="answers")(pooled)
    thumb = layers.Dense(THUMB_DIM, dtype="float32", name="thumbnail")(pooled)
    return keras.Model(image, [answers, thumb], name="patch_encoder_thumbnail")


def masked_mse(y_true, y_pred):
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def thumbnail_mse(y_true, y_pred):
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    y_true = ops.cast(y_true, "float32")
    return ops.mean((y_pred - y_true) ** 2)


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
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_model()
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=[masked_mse, thumbnail_mse], loss_weights=[1.0, AUX_WEIGHT])
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    norm = {}

    def prepare(x_u8, rows, r):
        x = augment(x_u8, r)
        t = (thumbnail(x) - norm["mu"]) / norm["sd"]
        return x, [targets[rows], t.astype(np.float32)]

    def fit(x, ys):
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x, ys, return_dict=True)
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
                if not norm:
                    t0 = thumbnail(x)
                    norm["mu"] = float(t0.mean())
                    norm["sd"] = float(t0.std()) + 1e-6
                fit(*prepare(x, rows, rng))
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and norm and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=12)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    item = prepare(np.asarray(cache[rows]), rows, r)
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
                    x, ys = ready.get(timeout=1.0)
                except queue.Empty:
                    continue
                fit(x, ys)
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
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = model.predict_on_batch(x)
        if isinstance(out, dict):
            out = out["answers"]
        elif isinstance(out, (list, tuple)):
            out = out[0]
        out = np.asarray(out, dtype=np.float64).reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
