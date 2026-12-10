"""The best file (candidate 2afd62221ffb: dihedral augmentation, uint8 memmap cache of the 128 px views) with
ONE change: which tokens make up the training sequence.

The crop, the patching, the network, the answer (30 sigmoids, masked MSE), the augmentation, the cache, the
time-based learning-rate schedule and the 8-view test-time mean are unchanged.

Why: every run so far was short of optimiser steps, not overfitting. Its training loss ended about equal to
its validation MSE. Gains came from pushing more images through in the same time, and anything that made each
image dearer lost. With the cache in place, the network itself (float32, 64 tokens) is now the most likely
limit on speed. The masked-autoencoder and FLIP papers (arXiv:2111.06377, arXiv:2212.00794) show that a ViT can
be trained on a random subset of its patch tokens. Its cost per image then falls roughly in proportion. FLIP
finishes with a short phase on all tokens, so that the full sequence seen at test is not new to the network.

What changes:
  * The 64 patch tokens get their learned positions as before. Then a weightless layer keeps only the tokens
    whose indices arrive as a second model input. It selects them with a one-hot matrix product, which is a
    plain gather.
  * For the first 85% of the budget every training image keeps a fresh random 32 of its 64 tokens. The 6 blocks,
    the mean pool and the read-out then run on a sequence of 32. MLP cost is halved and attention cost quartered.
  * For the last 15% of the budget (where the cosine learning rate is already low) every image keeps all 64
    tokens. This is the unmasked tuning phase. It is a second input shape, so it is compiled once more.
  * At test all 64 tokens are kept, and the result is averaged over the 8 dihedral views as before.
The optimiser state carries over from one phase to the next. The returned model is the one network, with the
token indices as its second input.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file with random token dropping: each training image keeps a random 32 of its 64 patch tokens for the first 85% of the budget (about half the GPU work per image), all 64 for the last 15% and at test"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB), random dihedral transform in training, 8x8 grid of 16 px patches, linear embedding, learned positions; training keeps a random 32 of the 64 tokens per image until 85% of the budget, then all 64"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the kept output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "all 64 tokens kept; the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
KEEP = 32
FULL_FROM = 0.85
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


def keep_indices(n, keep, rng):
    """(n, keep) int32 token indices: a random subset per image, or all tokens in order."""
    if keep >= N_TOKENS:
        return np.tile(np.arange(N_TOKENS, dtype=np.int32), (n, 1))
    return np.argsort(rng.random((n, N_TOKENS)), axis=1)[:, :keep].astype(np.int32)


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
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, VIEW, VIEW, 3))


def _load_and_store(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return rows, x


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    class TokenSubset(layers.Layer):
        """Weightless: keeps the tokens whose indices are given (a gather written as a one-hot product)."""

        def call(self, inputs):
            tokens, idx = inputs
            pick = ops.one_hot(idx, N_TOKENS, dtype=tokens.dtype)   # (B, K, 64)
            return ops.matmul(pick, tokens)                         # (B, K, width)

    image = keras.Input((VIEW, VIEW, 3), name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)
    x = layers.Reshape((N_TOKENS, WIDTH))(x)
    x = AddPositions(name="positions")(x)
    x = TokenSubset(name="token_subset")([x, keep])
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
    return keras.Model([image, keep], out, name="token_subset_encoder")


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
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    idx_rng = np.random.default_rng(7)

    def fit(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        keep = N_TOKENS if done >= FULL_FROM else KEEP
        idx = keep_indices(len(x), keep, idx_rng)
        model.optimizer.learning_rate.assign(rate(done))
        model.reset_metrics()
        logs = model.train_on_batch([x, idx], y, return_dict=True)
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

    all_tokens = np.tile(np.arange(N_TOKENS, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, 1))

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.float32)
        out = np.asarray(model.predict_on_batch([x, all_tokens]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
