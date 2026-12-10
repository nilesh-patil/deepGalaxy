"""Rung 0 with a faster and augmented recipe. The tokenisation, the network and the posing of the answer
are left exactly as they are.

Unchanged from rung 0 (5e3c7ad7ce3e): the central 256 px of the image at half resolution (128 px, RGB),
an 8 x 8 grid of 16 px patches, one linear patch projection, learned positions, 6 pre-norm encoder blocks
of width 192 (3 heads, MLP 768), the mean over the 64 output tokens, 30 sigmoid outputs, masked MSE,
AdamW (weight decay 0.05), batch 128, warm-up to 5e-4 over 5% of the budget, then a cosine to zero.

What changes is the recipe, which is one kind of change. Rung 0 ended with training loss close to
validation MSE, so it is short of optimiser steps and is not overfitting. Every part of this change aims
at more useful images per second:
  * view cache: during the first pass over the training split, the loader processes decode the jpegs as
    before and also write each 128 px uint8 view into a disk-backed numpy memmap. After that pass the
    loader processes stop, and 3 sampler threads draw shuffled batches straight from the cache, so the
    jpegs are not decoded again;
  * uint8 batches go to the GPU (4x less to move than float32) and are scaled to 0..1 inside the model;
  * bf16 mixed precision (keras policy mixed_bfloat16); the output layer and the loss stay in float32;
  * random dihedral augmentation: each training view gets one of the 8 exact rot90/flip pixel
    permutations, chosen at random per image. A galaxy has no preferred orientation (arXiv:2102.08414
    trains on flips and rotations), so this multiplies the effective data at no GPU cost;
  * test-time augmentation: the prediction is the mean of the 30 sigmoid outputs over the 8 dihedral views.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "rung 0 with a faster recipe: uint8 view cache filled during the first pass, bf16 mixed precision, random per-image rot90/flip augmentation, 8-view dihedral test-time mean"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, uint8 scaled to 0..1 in the model) cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions; random rot90/flip in training"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the mean over the 8 dihedral views of the 30 sigmoid values gives the 30 vote fractions; nothing is renormalised within a question"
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
PREDICT_BATCH = 64
WORKERS = 7            # loader processes for the first pass
SAMPLERS = 3           # threads drawing batches from the cache after the first pass
AHEAD = 24             # batches in preparation during the first pass


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))    # 2x2 block average: 212 px
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(x, t):
    """Transform t (0..7) of the dihedral group applied to a batch (n, H, W, C) of square views."""
    y = np.rot90(x, t % 4, axes=(1, 2))
    if t >= 4:
        y = y[:, :, ::-1]
    return y


def random_dihedral(x, rng):
    """Each view of the batch under its own random rot90/flip."""
    x = np.asarray(x)
    k = rng.integers(0, 8, len(x))
    out = np.empty(x.shape, dtype=x.dtype)
    for t in range(8):
        idx = np.flatnonzero(k == t)
        if len(idx):
            out[idx] = dihedral(x[idx], t)
    return out


# --- loader processes (first pass only): decode, write into the cache, hand the batch back ---
_SPLIT = None
_CACHE = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, VIEW, VIEW, 3))


def _load_batch(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return x, _SPLIT.targets[rows]


def cache_dir(n_bytes):
    """A writable directory with room for the cache; disk-backed places first."""
    for base in ("/var/tmp", tempfile.gettempdir(), os.getcwd()):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK) and shutil.disk_usage(base).free > 1.3 * n_bytes:
                return tempfile.mkdtemp(prefix="views_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="views_")


class Feed:
    """First pass: loader processes decode jpegs (and fill the cache). Afterwards: threads read the cache."""

    def __init__(self, split, path, n):
        self.split, self.path, self.n = split, path, n
        self.rng = np.random.default_rng(0)
        order = self.rng.permutation(n)
        pad = (-n) % BATCH   # the last chunk wraps around, so every row is cached and every batch is full
        order = np.concatenate([order, order[:pad]])
        self.chunks = deque(order.reshape(-1, BATCH))
        self.pool = multiprocessing.get_context("spawn").Pool(
            WORKERS, initializer=_init_worker, initargs=(split, path, n))
        self.pending = deque()
        self.queue = None
        self.cache = None
        self.stop = threading.Event()
        self.threads = []

    def next(self):
        if self.pool is not None:
            while self.chunks and len(self.pending) < AHEAD:
                self.pending.append(self.pool.apply_async(_load_batch, (self.chunks.popleft(),)))
            if self.pending:
                x, y = self.pending.popleft().get()
                return random_dihedral(x, self.rng), y
            self.pool.terminate()   # every row is in the cache now
            self.pool = None
            self._start_samplers()
        return self.queue.get()

    def _start_samplers(self):
        self.cache = np.memmap(self.path, dtype=np.uint8, mode="r", shape=(self.n, VIEW, VIEW, 3))
        self.queue = queue.Queue(maxsize=32)
        for s in range(SAMPLERS):
            t = threading.Thread(target=self._sample, args=(s + 1,), daemon=True)
            t.start()
            self.threads.append(t)

    def _sample(self, seed):
        rng = np.random.default_rng(seed)
        targets = self.split.targets
        while not self.stop.is_set():
            order = rng.permutation(self.n)
            for lo in range(0, self.n - BATCH + 1, BATCH):
                rows = np.sort(order[lo:lo + BATCH])
                x = random_dihedral(np.asarray(self.cache[rows]), rng)
                y = np.asarray(targets[rows], dtype=np.float32)
                while not self.stop.is_set():
                    try:
                        self.queue.put((x, y), timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if self.stop.is_set():
                    return

    def close(self):
        self.stop.set()
        if self.pool is not None:
            self.pool.terminate()
            self.pool = None
        for t in self.threads:
            t.join(timeout=1.0)
        self.cache = None


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class ToUnit(layers.Layer):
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

    class MeanOverTokens(layers.Layer):
        """The mean over the output tokens (no weights)."""

        def call(self, x):
            return ops.mean(x, axis=1)

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = ToUnit(name="to_unit")(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, padding="valid", name="patch_projection")(x)   # linear map of every 16x16x3 patch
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
    x = MeanOverTokens(name="token_mean")(x)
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
    folder = cache_dir(n * VIEW * VIEW * 3)
    path = os.path.join(folder, "views.u8")
    blank = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))   # sparse file, filled by the loaders
    blank.flush()
    del blank
    feed = Feed(split, path, n)   # spawned before keras is imported, so the loaders stay light

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)

    stop_before = 20 if ctx.train_seconds >= 300 else 8   # seconds kept back so that train() returns in time
    try:
        while ctx.time_left() > stop_before:
            x, y = feed.next()
            model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))
    finally:
        feed.close()
        shutil.rmtree(folder, ignore_errors=True)

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.uint8)
        k = len(x)
        if k < PREDICT_BATCH:   # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - k,) + x.shape[1:], np.uint8)])
        views = np.concatenate([np.ascontiguousarray(dihedral(x, t)) for t in range(8)])
        out = np.asarray(model.predict_on_batch(views), dtype=np.float64)
        out = out.reshape(8, PREDICT_BATCH, 30).mean(axis=0)[:k]
        return np.clip(out, 0.0, 1.0)

    return {"predict": predict, "model": model}
