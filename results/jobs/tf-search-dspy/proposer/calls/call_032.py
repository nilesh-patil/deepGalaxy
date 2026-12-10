"""The dihedral rung-0 file (77cfa9d4bbec) with only its input pipeline changed, so that more images go
through the same network in the same wall-clock budget.

Kept exactly as in 77cfa9d4bbec: the sequence, the network, the answer and the augmentation.
  * Sequence: the central 256 px at half resolution (128 px), an 8 x 8 grid of 16 px patches, a linear
    patch embedding and learned positions.
  * Network: 6 pre-norm encoder blocks of width 192 (3 heads, MLP 768), the mean over the 64 output tokens,
    and 30 sigmoid outputs.
  * Loss: masked MSE on the vote fractions of the asked questions.
  * Augmentation: a random element of the dihedral group of the square per training view, and the mean
    over the 8 dihedral views at test.
  * Optimiser: AdamW (weight decay 0.05), batch 128, warm-up to 5e-4 over 5% of the budget, then a cosine
    to zero.

What changes (recipe, throughput only). The training loss ends near the validation error, so the model is
short of optimiser steps rather than overfitting. In the given files every step re-decodes 128 full
424 px jpegs on the CPU.
  1. First pass over the training split. The loader processes decode as before, and they also write each
     128 px uint8 view into a numpy memmap file. The first pass is padded to whole batches, so every row
     gets written.
  2. After that pass the loader pool is shut down. Three sampler threads in the main process cut batches
     straight from the memmap, which sits in the page cache. They apply the random dihedral transforms as
     exact array permutations, vectorised per transform.
  3. Batches stay uint8 all the way to the model, which rescales them itself. Computation uses bf16 mixed
     precision; the output layer is kept in float32.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "77cfa9d4bbec with a faster input pipeline only: 128 px uint8 views cached in a memmap during the first pass then sampled and augmented by threads, uint8 batches, bf16 mixed precision"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly rotated by a multiple of 90 deg and mirrored in training, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128             # side of the centre view the network sees, in half-resolution pixels
PATCH = 16
GRID = VIEW // PATCH   # 8 patches a side
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05          # share of the time budget spent on the linear warm-up
PREDICT_BATCH = 64     # images per prediction call; 8 views each go through the network at once
N_VIEWS = 8
WORKERS = 7            # loader processes during the first pass
SAMPLERS = 3           # sampler threads once the cache is full
AHEAD = 24             # batches in flight


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))    # 2x2 block average: 212 px
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(v, k):
    """Element k (0..7) of the dihedral group of the square applied to an (H, W, C) array."""
    v = np.rot90(v, k % 4, axes=(0, 1))
    if k >= 4:
        v = v[:, ::-1]
    return v


def augment(x, ks):
    """Element ks[i] of the dihedral group applied to image i of an (B, H, W, C) batch; vectorised per element."""
    out = np.empty_like(x)
    for k in range(N_VIEWS):
        idx = np.nonzero(ks == k)[0]
        if idx.size == 0:
            continue
        v = np.rot90(x[idx], k % 4, axes=(1, 2))
        if k >= 4:
            v = v[:, :, ::-1]
        out[idx] = v
    return out


# --- loader processes (first pass only): decode, write the view into the cache, return an augmented batch ---
_SPLIT = None
_RNG = None
_CACHE = None


def _init_worker(split, path, n):
    global _SPLIT, _RNG, _CACHE
    _SPLIT = split
    _RNG = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, VIEW, VIEW, 3))


def _load_batch(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    ks = _RNG.integers(0, N_VIEWS, size=len(rows))
    return augment(x, ks), _SPLIT.targets[rows]


def cache_path(n):
    """A fresh file for the uint8 view cache, in a directory with room for it."""
    need = n * VIEW * VIEW * 3 + (2 << 30)
    for d in (os.getcwd(), tempfile.gettempdir()):
        try:
            if os.access(d, os.W_OK) and shutil.disk_usage(d).free > need:
                return os.path.join(tempfile.mkdtemp(prefix="viewcache_", dir=d), "views.u8")
        except OSError:
            continue
    return os.path.join(tempfile.mkdtemp(prefix="viewcache_"), "views.u8")


def batches(split, n, path):
    """First pass through loader processes (filling the cache), then threads sampling from the cache, for ever."""
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    pad = (-n) % BATCH
    order = np.concatenate([order, order[:pad]])          # every row is in the first pass
    first = order.reshape(-1, BATCH)

    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))
    try:
        pending, nxt = deque(), 0
        while nxt < len(first) and len(pending) < AHEAD:
            pending.append(pool.apply_async(_load_batch, (first[nxt],)))
            nxt += 1
        while pending:
            item = pending.popleft().get()
            if nxt < len(first):
                pending.append(pool.apply_async(_load_batch, (first[nxt],)))
                nxt += 1
            yield item
    finally:
        pool.terminate()

    # --- the cache is full: threads cut batches from it ---
    cache = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, VIEW, VIEW, 3))
    targets = split.targets
    lock = threading.Lock()
    stop = threading.Event()
    q = queue.Queue(maxsize=AHEAD)

    def row_source():
        r = np.random.default_rng(1)
        while True:
            o = r.permutation(n)
            for lo in range(0, n - BATCH + 1, BATCH):
                yield o[lo:lo + BATCH]

    source = row_source()

    def sampler(seed):
        r = np.random.default_rng(seed)
        while not stop.is_set():
            with lock:
                rows = next(source)
            rows = np.sort(rows)
            x = np.asarray(cache[rows])
            ks = r.integers(0, N_VIEWS, size=len(rows))
            item = (augment(x, ks), targets[rows])
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue

    threads = [threading.Thread(target=sampler, args=(100 + s,), daemon=True) for s in range(SAMPLERS)]
    for t in threads:
        t.start()
    try:
        while True:
            try:
                item = q.get(timeout=1.0)
            except queue.Empty:
                if not any(t.is_alive() for t in threads):
                    raise RuntimeError("all sampler threads stopped")
                continue
            yield item
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=2.0)


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + ops.cast(self.table, tokens.dtype)

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)   # a linear map of every 16x16x3 patch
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
    x = layers.GlobalAveragePooling1D()(x)   # the mean over the 64 output tokens
    out = layers.Dense(n_outputs, activation=output_activation, dtype="float32", name="answers")(x)
    return keras.Model(image, out, name="patch_encoder")


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    from keras import ops

    y_true = ops.cast(y_true, "float32")
    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def rate(done):
    """Learning rate after the share ``done`` of the time budget: linear warm-up, then a cosine to zero."""
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    split = ctx.train_split()
    n = len(split)
    path = cache_path(n)
    np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3)).flush()   # sparse file, filled by the loaders
    feed = batches(split, n, path)
    first_item = None
    try:
        first_item = next(feed)   # starts the loader processes before JAX starts
    except Exception:
        feed.close()
        raise

    import keras

    keras.utils.set_random_seed(0)
    keras.config.set_dtype_policy("mixed_bfloat16")
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
    stop_before = 15 if ctx.train_seconds >= 300 else 5   # seconds kept back so that train() returns in time
    try:
        while ctx.time_left() > stop_before:
            if first_item is not None:
                x, y = first_item
                first_item = None
            else:
                x, y = next(feed)
            model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))
    finally:
        feed.close()
        try:
            shutil.rmtree(os.path.dirname(path), ignore_errors=True)
        except Exception:
            pass

    def predict(images):
        base = [np.ascontiguousarray(view(im)) for im in images]
        n_img = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - n_img)   # one fixed shape, so the prediction step is compiled once
        # layout: view k of image i at row k * PREDICT_BATCH + i
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.uint8)
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:n_img], 0.0, 1.0)

    return {"predict": predict, "model": model}
