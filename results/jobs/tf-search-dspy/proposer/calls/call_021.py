"""The best file (candidate 80cf30826068: d7eb6ceb3b44's fast pipeline, meaning the uint8 memmap view cache, bfloat16
mixed precision, uint8 input cast in the model, 5 sampler threads, dihedral augmentation and the 8-view
test-time mean, plus shifted patch tokenisation) with ONE change to how a galaxy becomes a sequence: random
token dropping during training.

What stays the same: the network body, the answer (30 sigmoids, masked MSE), the augmentation, the cache
pipeline, the optimiser and schedule, and the test-time mean.

Why: the network is short of optimiser steps, not overfitting. The training loss ends at about the validation
MSE. After the cache and bf16, the steps are bound by GPU arithmetic: adding shifted patch tokenisation alone
dropped the speed from about 7,400 to about 5,300 images per second. In masked-token training (FLIP, MAE), a
transformer runs only on a subset of the tokens, so each step costs about half. The random subset also acts as
an augmentation.

What changes:
  * Each training image is reduced to 32 of its 64 shifted patch tokens: the central 4x4 tokens, where the
    bulge, bar and inner arms lie, are always kept, plus 16 of the 48 outer tokens picked at random per image.
    The tokens are gathered BEFORE the layer norm and the linear patch projection, so the projection and all
    6 blocks run on 32 tokens. The learned position of each kept token is gathered with it.
  * The model takes a second input, the indices of the kept tokens (int32, shape (B, K)).
  * Dropping is used only in the cache phase, while the elapsed fraction of the budget is below 0.85. The
    first pass is limited by the jpeg loaders, so it uses all 64 tokens; dropping there would buy nothing.
    The last 15% of the budget uses all 64 tokens again, so the model ends on the same sequence it sees at
    test. The JIT keeps one compiled step per shape, so the switch back costs nothing; the 32-token shape
    compiles once at the start of the cache phase, about 10 s.
  * At test, all 64 tokens are used.

Expected speed: the cache phase about 1.4 to 1.7x faster, since the in-model shifted patch construction still
runs over the whole view. The first pass is unchanged.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file with random token dropping in training: central 4x4 shifted patch tokens always kept plus 16 of the 48 outer ones (32 of 64) during the cache phase, all 64 for the first pass and the last 15% of the budget and at test; about 1.5x cheaper steps"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB, pixel/255), random dihedral transform in training, concatenated with 4 copies shifted 8 px along the diagonals (15 channels), cut into an 8x8 grid of 16 px patches (3840 numbers each); in the cache phase of training only the central 16 tokens plus 16 random outer tokens are kept (32 of 64), all 64 otherwise and at test; kept patches are layer-normalised, linearly embedded, and given their learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "with all 64 tokens kept, the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
SHIFT = PATCH // 2
N_COPIES = 5
PATCH_DIM = PATCH * PATCH * 3 * N_COPIES
N_OUTER_KEEP = 16
DROP_UNTIL = 0.85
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

_ROWS, _COLS = np.divmod(np.arange(N_TOKENS), GRID)
_IS_CENTRE = (_ROWS >= 2) & (_ROWS <= 5) & (_COLS >= 2) & (_COLS <= 5)
CENTRE_IDX = np.nonzero(_IS_CENTRE)[0].astype(np.int32)
OUTER_IDX = np.nonzero(~_IS_CENTRE)[0].astype(np.int32)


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


def full_keep(b):
    return np.ascontiguousarray(np.tile(np.arange(N_TOKENS, dtype=np.int32), (b, 1)))


def drop_keep(b, rng):
    """Central 16 token indices + 16 random outer ones per image, (b, 32) int32."""
    pick = np.argsort(rng.random((b, len(OUTER_IDX))), axis=1)[:, :N_OUTER_KEEP]
    outer = OUTER_IDX[pick]
    centre = np.tile(CENTRE_IDX, (b, 1))
    return np.ascontiguousarray(np.concatenate([centre, outer], axis=1).astype(np.int32))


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


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class ShiftedPatches(layers.Layer):
        """Image + 4 diagonal half-patch shifts (zero filled), cut into flattened 16 px patches. No weights."""

        def call(self, image):
            s, v = SHIFT, VIEW
            p = ops.pad(image, [[0, 0], [s, s], [s, s], [0, 0]])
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
            return ops.reshape(x, (-1, N_TOKENS, PATCH_DIM))

        def compute_output_shape(self, shape):
            return (shape[0], N_TOKENS, PATCH_DIM)

    class KeepTokens(layers.Layer):
        """Gather the kept tokens: (B, 64, P) and (B, K) indices -> (B, K, P). No weights."""

        def call(self, inputs):
            x, keep = inputs
            keep = ops.cast(keep, "int32")
            b = ops.shape(keep)[0]
            flat = ops.reshape(x, (-1, PATCH_DIM))
            offset = ops.expand_dims(ops.arange(b, dtype="int32") * N_TOKENS, 1)
            return ops.take(flat, keep + offset, axis=0)

        def compute_output_shape(self, shapes):
            xs, ks = shapes
            return (xs[0], ks[1], xs[2])

    class PositionsAt(layers.Layer):
        """One learned vector per grid position; the vectors of the kept positions are added to the tokens."""

        def build(self, shapes):
            self.table = self.add_weight(shape=(N_TOKENS, shapes[0][-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, keep = inputs
            pos = ops.take(self.table, ops.cast(keep, "int32"), axis=0)
            return tokens + ops.cast(pos, tokens.dtype)

        def compute_output_shape(self, shapes):
            return shapes[0]

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patches")(x)
    x = KeepTokens(name="keep_tokens")([x, keep])
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
    x = PositionsAt(name="positions")([x, keep])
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
    return keras.Model([image, keep], out, name="token_drop_shifted_patch_encoder")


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
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    keep_all = full_keep(BATCH)

    def elapsed():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    def fit(x, keep, y):
        model.optimizer.learning_rate.assign(rate(elapsed()))
        model.reset_metrics()
        logs = model.train_on_batch([x, keep], y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))

    stop = threading.Event()
    drop = threading.Event()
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
                fit(augment(x, rng), keep_all, targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            if elapsed() < DROP_UNTIL:
                drop.set()
            ready = queue.Queue(maxsize=12)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    x = augment(np.asarray(cache[rows]), r)
                    keep = drop_keep(BATCH, r) if drop.is_set() else keep_all
                    item = (x, keep, targets[rows])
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
                if drop.is_set() and elapsed() >= DROP_UNTIL:
                    drop.clear()
                try:
                    x, keep, y = ready.get(timeout=1.0)
                except queue.Empty:
                    continue
                fit(x, keep, y)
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

    keep_predict = full_keep(N_VIEWS * PREDICT_BATCH)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch([x, keep_predict]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
