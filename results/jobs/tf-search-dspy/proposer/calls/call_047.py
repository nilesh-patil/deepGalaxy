"""Rung 0 with a faster, augmented training recipe. The sequence, the network and the answer are unchanged.

What stays as in rung 0 (patch_sigmoid):
* the central 256 px of the image at half resolution (128 px, RGB) as an 8 x 8 grid of 16 px patches;
* a linear patch embedding and learned positions;
* 6 pre-norm encoder blocks of width 192 (3 heads, MLP 768) and the mean over the 64 output tokens;
* 30 sigmoid outputs trained by masked MSE;
* AdamW (weight decay 0.05), batch 128, warm-up to 5e-4 over 5% of the budget, then a cosine to zero.

What changes is the recipe. Rung 0 is short of optimiser steps, not overfitting, and it saw every image the same
way up. The changes:
* The 128 px uint8 views are kept in a RAM cache (about 8.4 GB). Loader processes do the full jpeg decode only
  during the first pass. The pool is then closed, and later batches are cut from the cache by a sampler thread.
* bf16 mixed precision. The batch reaches the model as uint8 and is cast inside it. The output layer stays float32.
* Every training image is shown under a random one of the 8 exact rot90/flip pixel permutations. A galaxy has no
  preferred orientation; arXiv:2102.08414 trains on random flips and rotations too.
* At prediction time the sigmoid outputs are averaged over the 8 views of each image.
* The prediction step is compiled before train() returns.
"""

import multiprocessing
import queue
import threading
from collections import deque

import numpy as np

IDEA = "rung 0 with a faster augmented recipe: uint8 RAM cache of the views after the first pass, bf16 mixed precision, a random rot90/flip per image, 8-view TTA mean"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB) under a random one of 8 rot90/flip views, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 rot90/flip views of the image; nothing is renormalised within a question"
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
AHEAD = 24             # batches being decoded at any time during the first pass
QUEUE = 8              # ready batches waiting for the training loop


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))    # 2x2 block average: 212 px
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(x, t):
    """View t (0..7) of a batch (n, H, W, C): an optional left-right flip, then t % 4 quarter turns."""
    if t & 4:
        x = x[:, :, ::-1]
    return np.rot90(x, t & 3, axes=(1, 2))


def augment(x, rng):
    """Every image of the batch under its own random one of the 8 views."""
    k = rng.integers(0, 8, size=len(x))
    out = np.empty_like(x)
    for t in range(8):
        sel = np.flatnonzero(k == t)
        if len(sel):
            out[sel] = dihedral(x[sel], t)
    return out


# --- loader processes, used for the first pass only: each turns a list of row numbers into a uint8 batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    return np.stack([view(_SPLIT.image(int(i))) for i in rows])


class Feeder:
    """A sampler thread. The first pass decodes through the pool and fills the RAM cache; later passes read the cache."""

    def __init__(self, split, pool):
        self.targets = split.targets
        self.n = len(split)
        self.pool = pool
        self.pool_open = True
        self.cache = np.empty((self.n, VIEW, VIEW, 3), np.uint8)
        self.q = queue.Queue(maxsize=QUEUE)
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def close_pool(self):
        if self.pool_open:
            self.pool_open = False
            try:
                self.pool.terminate()
            except Exception:
                pass

    def _put(self, item):
        while not self.stop.is_set():
            try:
                self.q.put(item, timeout=0.5)
                return True
            except queue.Full:
                pass
        return False

    def _run(self):
        try:
            rng = np.random.default_rng(0)
            order = rng.permutation(self.n)
            n_full = (self.n // BATCH) * BATCH
            first = [np.sort(order[lo:lo + BATCH]) for lo in range(0, n_full, BATCH)]
            pending = deque()
            nxt = 0
            for _ in range(len(first)):
                while nxt < len(first) and len(pending) < AHEAD:
                    pending.append((first[nxt], self.pool.apply_async(_load_batch, (first[nxt],))))
                    nxt += 1
                rows, res = pending.popleft()
                while True:
                    try:
                        x = res.get(timeout=1.0)
                        break
                    except multiprocessing.TimeoutError:
                        if self.stop.is_set():
                            return
                if self.stop.is_set():
                    return
                self.cache[rows] = x
                if not self._put((augment(x, rng), self.targets[rows])):
                    return
            self.close_pool()   # every later batch comes from the cache
            filled = order[:n_full]
            while not self.stop.is_set():
                perm = rng.permutation(filled)
                for lo in range(0, n_full, BATCH):
                    rows = np.sort(perm[lo:lo + BATCH])
                    if not self._put((augment(self.cache[rows], rng), self.targets[rows])):
                        return
        except Exception as e:   # handed to the training loop
            self.error = e

    def get(self):
        """The next batch, or None after a 1 s wait."""
        if self.error is not None:
            raise self.error
        try:
            return self.q.get(timeout=1.0)
        except queue.Empty:
            if not self.thread.is_alive() and self.error is None:
                raise RuntimeError("the sampler thread stopped")
            return None


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class ToUnit(layers.Layer):
        """uint8 pixels to the compute dtype, divided by 255."""

        def call(self, x):
            return ops.cast(x, self.compute_dtype) / 255.0

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + ops.cast(self.table, tokens.dtype)

    class TokenMean(layers.Layer):
        """The mean over the output tokens."""

        def call(self, x):
            return ops.mean(x, axis=1)

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = ToUnit(name="to_unit")(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, padding="valid", name="patch_projection")(x)   # a linear map of every 16x16x3 patch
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
    x = TokenMean(name="token_mean")(x)   # the mean over the 64 output tokens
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


def eight_views(x):
    """(n, H, W, C) -> (8 n, H, W, C): the 8 rot90/flip views, view by view."""
    return np.concatenate([np.ascontiguousarray(dihedral(x, t)) for t in range(8)])


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feeder = Feeder(split, pool)
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
    stop_before = 25 if ctx.train_seconds >= 300 else 15   # seconds kept back: shut-down and the predict compile
    try:
        while ctx.time_left() > stop_before:
            item = feeder.get()
            if item is None:
                continue
            x, y = item
            model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))
    finally:
        feeder.stop.set()
        feeder.close_pool()

    # compile the prediction step for its one fixed shape before returning
    model.predict_on_batch(np.zeros((8 * PREDICT_BATCH, VIEW, VIEW, 3), np.uint8))
    feeder.cache = None   # release the RAM cache

    def predict(images):
        x = np.stack([view(im) for im in images])
        n = len(x)
        if n < PREDICT_BATCH:   # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.uint8)])
        p = np.asarray(model.predict_on_batch(eight_views(x)), dtype=np.float64)
        p = p.reshape(8, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(p[:n], 0.0, 1.0)

    return {"predict": predict, "model": model}
