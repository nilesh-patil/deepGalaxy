"""Candidate 77cfa9d4bbec (rung 0 plus dihedral augmentation and 8-view TTA) with one change: the recipe
that moves images through the network. The aim is more optimiser steps in the same wall-clock budget.

Unchanged from 77cfa9d4bbec:
* the sequence: the central 256 px at half resolution (128 px), an 8 x 8 grid of 16 px patches, a linear
  patch embedding and learned positions;
* the network: 6 pre-norm encoder blocks of width 192 (3 heads, MLP 768), the mean over the 64 output
  tokens, 30 sigmoid outputs;
* the training: masked MSE on the vote fractions of asked questions; AdamW (weight decay 0.05), batch 128,
  warm-up to 5e-4 over the first 5% of the budget, then a cosine to zero;
* random dihedral augmentation of every training view, and the mean over the 8 dihedral views at test.

What changes is the recipe that feeds the network:
1. A view cache. The 128 px uint8 views (49152 bytes each, about 8.4 GB for the split) go into a numpy
   memmap file. During the first pass over the training split, the 7 loader processes decode the jpegs
   as before. Each process writes its views into the cache and also returns an augmented batch, so the
   first pass also trains the network. After that pass the loader processes are stopped. From then on,
   batches are drawn from the cache by a few threads in the main process. Each draw is a row gather plus
   an exact rot90/flip, with no jpeg decoding at all.
2. uint8 batches. Batches stay uint8 all the way to the GPU, which is 4x less to copy. The model casts
   them and scales them by 1/255 in a weightless first layer.
3. bf16 mixed precision for the trunk. The output layer and the loss stay float32.

The run is short of optimiser steps, not overfitting: the training loss ends near the validation MSE.
So throughput is the lever this file pulls. Nothing about the sequence or the answer changes.
"""

import itertools
import multiprocessing
import os
import shutil
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

IDEA = "77cfa9d4bbec with a faster recipe: uint8 128 px views cached in a memmap during the first pass then sampled by threads, uint8 batches cast in the model, bf16 mixed precision"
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
WORKERS = 7            # loader processes for the first pass (jpeg decoding)
SAMPLERS = 4           # threads that draw batches from the cache after the first pass
AHEAD = 24             # batches in preparation at any time


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))    # 2x2 block average: 212 px
    lo = (half.shape[0] - VIEW) // 2
    return np.ascontiguousarray(half[lo:lo + VIEW, lo:lo + VIEW, :3])


def dihedral(v, k):
    """Element k (0..7) of the dihedral group of the square applied to an (H, W, C) array."""
    v = np.rot90(v, k % 4, axes=(0, 1))
    if k >= 4:
        v = v[:, ::-1]
    return v


def dihedral_batch(x, ks):
    """Element ks[i] of the dihedral group applied to image i of an (N, H, W, C) uint8 array."""
    out = np.empty_like(x)
    for k in range(N_VIEWS):
        sel = np.nonzero(ks == k)[0]
        if len(sel) == 0:
            continue
        v = np.rot90(x[sel], k % 4, axes=(1, 2))
        if k >= 4:
            v = v[:, :, ::-1]
        out[sel] = v
    return out


def cache_dir():
    """A writable directory with room for the view cache."""
    for d in (os.getcwd(), tempfile.gettempdir(), os.path.expanduser("~")):
        try:
            if os.access(d, os.W_OK) and shutil.disk_usage(d).free > 12e9:
                return d
        except OSError:
            pass
    return tempfile.gettempdir()


# --- loader processes (first pass only): decode, write the view into the cache, return an augmented batch ---
_SPLIT = None
_CACHE = None
_RNG = None


def _init_worker(split, path, n_rows):
    global _SPLIT, _CACHE, _RNG
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n_rows, VIEW, VIEW, 3))
    _RNG = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))


def _load_batch(rows):
    views = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = views
    ks = _RNG.integers(0, N_VIEWS, size=len(rows))
    return dihedral_batch(views, ks), _SPLIT.targets[rows]


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class ToUnitRange(layers.Layer):
        """uint8 pixels to the compute dtype, divided by 255 (no weights)."""

        def call(self, x):
            return ops.cast(x, self.compute_dtype) / 255.0

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + ops.cast(self.table, tokens.dtype)

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = ToUnitRange(name="to_unit_range")(image)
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

    y_pred = ops.cast(y_pred, "float32")
    y_true = ops.cast(y_true, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def rate(done):
    """Learning rate after the share ``done`` of the time budget: linear warm-up, then a cosine to zero."""
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    split = ctx.train_split()
    n_rows = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)

    workdir = tempfile.mkdtemp(prefix="viewcache_", dir=cache_dir())
    path = os.path.join(workdir, "views.u8")
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n_rows, VIEW, VIEW, 3))

    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker,
                                                     initargs=(split, path, n_rows))
    state = {"pool": pool, "executor": None}

    # first pass: every row once, in a shuffled order; the last chunk is padded to a full batch
    order = np.random.default_rng(0).permutation(n_rows)
    chunks = []
    for lo in range(0, n_rows, BATCH):
        c = order[lo:lo + BATCH]
        if len(c) < BATCH:
            c = np.concatenate([c, order[:BATCH - len(c)]])
        chunks.append(c)

    def from_cache(rows, seed):
        r = np.random.default_rng(seed)
        rows = np.sort(rows)
        x = np.asarray(cache[rows])
        return dihedral_batch(x, r.integers(0, N_VIEWS, size=len(rows))), targets[rows]

    def feed():
        pending = deque()
        source = iter(chunks)

        def refill():
            while len(pending) < AHEAD:
                c = next(source, None)
                if c is None:
                    return
                pending.append(pool.apply_async(_load_batch, (c,)))

        refill()
        while pending:
            res = pending.popleft().get()
            refill()
            yield res
        # every view is in the cache now: stop the decoders and sample from the cache with threads
        pool.terminate()
        state["pool"] = None
        executor = ThreadPoolExecutor(SAMPLERS)
        state["executor"] = executor
        rng = np.random.default_rng(1)
        seeds = itertools.count(1000)

        def rows():
            while True:
                perm = rng.permutation(n_rows)
                for lo in range(0, n_rows - BATCH + 1, BATCH):
                    yield perm[lo:lo + BATCH]

        row_source = rows()
        queue = deque()
        while True:
            while len(queue) < AHEAD:
                queue.append(executor.submit(from_cache, next(row_source), next(seeds)))
            yield queue.popleft().result()

    batches = feed()
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
    stop_before = 15 if ctx.train_seconds >= 300 else 5   # seconds kept back so that train() returns in time
    while ctx.time_left() > stop_before:
        x, y = next(batches)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))

    if state["pool"] is not None:
        state["pool"].terminate()
    if state["executor"] is not None:
        state["executor"].shutdown(wait=False, cancel_futures=True)
    shutil.rmtree(workdir, ignore_errors=True)   # the mapping stays valid until it is dropped

    def predict(images):
        base = [view(im) for im in images]
        n = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - n)   # one fixed shape, so the prediction step is compiled once
        # layout: view k of image i at row k * PREDICT_BATCH + i
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.uint8)
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:n], 0.0, 1.0)

    return {"predict": predict, "model": model}
