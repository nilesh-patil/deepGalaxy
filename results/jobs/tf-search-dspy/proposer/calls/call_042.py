"""Rung 0 with a faster training recipe: same sequence, same network, same answer, more images per second.

What stays as rung 0: the central 256 px of the image at half resolution (128 px, RGB), an 8 x 8 grid of
16 px patches, one linear patch projection, learned positions, 6 pre-norm encoder blocks of width 192
(3 heads, MLP 768), the mean over the 64 output tokens, 30 sigmoid outputs, masked MSE on the vote
fractions of asked questions, AdamW (weight decay 0.05), batch 128, warm-up to 5e-4 over 5% of the budget
and then a cosine to zero.

What changes (CATEGORY "recipe": the input pipeline, precision, augmentation and test-time averaging):
* The network is short of optimiser steps, not overfitting. So the jpeg decode is paid once. During the
  first pass over the training split the loader processes decode every image and the main process stores
  each 128 px uint8 view in an in-memory array (about 8.4 GB). After that pass the loaders are stopped
  and a sampler thread draws shuffled batches straight from that array.
* Batches go to the GPU as uint8 (4x fewer bytes) and are scaled to 0..1 inside the model. The model runs
  in mixed bfloat16 with the output layer kept in float32.
* A galaxy has no preferred orientation. So every training image gets a random element of the 8-fold
  dihedral group (transpose, left-right flip, up-down flip, each with probability 1/2). This is exact
  pixel permutations applied inside the model on the GPU, and only while training.
* Prediction averages the sigmoid outputs over all 8 dihedral views of each image.
"""

import multiprocessing
import queue
import threading
from collections import deque

import numpy as np

IDEA = "rung 0 sequence and network with a faster recipe: 128 px views cached in RAM during the first pass, bf16 mixed precision, uint8 batches, random dihedral flips on the GPU, 8-view TTA mean"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB, uint8 scaled in the model), random dihedral transform in training; 8x8 grid of 16 px patches, one token per flattened patch, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views of the image are the 30 vote fractions; nothing is renormalised within a question"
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
    return np.ascontiguousarray(half[lo:lo + VIEW, lo:lo + VIEW, :3], dtype=np.uint8)


def dihedral_views(x):
    """All 8 dihedral views of a (n, H, W, 3) batch, stacked as 8 blocks of n images."""
    base = [x, x[:, :, ::-1], x[:, ::-1], x[:, ::-1, ::-1]]
    t = x.transpose(0, 2, 1, 3)
    base += [t, t[:, :, ::-1], t[:, ::-1], t[:, ::-1, ::-1]]
    return np.ascontiguousarray(np.concatenate(base, axis=0))


# --- loader processes (first pass only): each holds the training split and decodes a list of rows ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_views(rows):
    return rows, np.stack([view(_SPLIT.image(int(i))) for i in rows])


class Feeder:
    """First pass: decode with the loader pool and fill the cache. After it: shuffled batches from the cache."""

    def __init__(self, split):
        self.n = len(split)
        self.targets = np.asarray(split.targets, dtype=np.float32)
        self.cache = np.empty((self.n, VIEW, VIEW, 3), dtype=np.uint8)
        self.pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
        self.ready = queue.Queue(maxsize=QUEUE)
        self.stop = threading.Event()
        self.error = None
        self.cached = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _put(self, item):
        while not self.stop.is_set():
            try:
                self.ready.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _run(self):
        try:
            rng = np.random.default_rng(0)
            order = rng.permutation(self.n)
            chunks = [order[lo:lo + BATCH] for lo in range(0, self.n - BATCH + 1, BATCH)]
            if self.n % BATCH:
                chunks.append(order[-BATCH:])   # the last rows, so every row is decoded once
            pending, nxt = deque(), 0
            while (nxt < len(chunks) or pending) and not self.stop.is_set():
                while nxt < len(chunks) and len(pending) < AHEAD:
                    pending.append(self.pool.apply_async(_load_views, (chunks[nxt],)))
                    nxt += 1
                rows, x = pending.popleft().get()
                self.cache[rows] = x
                if not self._put((x, self.targets[rows])):
                    return
            if self.stop.is_set():
                return
            self.pool.terminate()
            self.cached = True
            while not self.stop.is_set():
                order = rng.permutation(self.n)
                for lo in range(0, self.n - BATCH + 1, BATCH):
                    rows = np.sort(order[lo:lo + BATCH])
                    if not self._put((self.cache[rows], self.targets[rows])):
                        return
        except Exception as exc:   # handed to the training loop, which raises it
            self.error = exc

    def get(self, ctx, stop_before):
        while ctx.time_left() > stop_before:
            if self.error is not None:
                raise self.error
            try:
                return self.ready.get(timeout=0.5)
            except queue.Empty:
                continue
        return None

    def close(self):
        self.stop.set()
        try:
            self.pool.terminate()
        except Exception:
            pass


def build_encoder():
    import keras
    from keras import layers, ops

    class DihedralFlip(layers.Layer):
        """Training only: a random transpose, left-right flip and up-down flip per image (8 dihedral views)."""

        def __init__(self, seed=0, **kwargs):
            super().__init__(**kwargs)
            self.seed_generator = keras.random.SeedGenerator(seed)

        def call(self, x, training=None):
            if not training:
                return x
            b = ops.shape(x)[0]
            bits = keras.random.uniform((b, 3), seed=self.seed_generator) < 0.5
            t = ops.reshape(bits[:, 0], (-1, 1, 1, 1))
            h = ops.reshape(bits[:, 1], (-1, 1, 1, 1))
            v = ops.reshape(bits[:, 2], (-1, 1, 1, 1))
            x = ops.where(t, ops.transpose(x, (0, 2, 1, 3)), x)
            x = ops.where(h, ops.flip(x, axis=2), x)
            x = ops.where(v, ops.flip(x, axis=1), x)
            return x

        def compute_output_shape(self, shape):
            return shape

    class PixelScale(layers.Layer):
        """uint8 pixels to 0..1 in the compute dtype."""

        def call(self, x):
            return ops.cast(x, self.compute_dtype) * (1.0 / 255.0)

        def compute_output_shape(self, shape):
            return shape

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + ops.cast(self.table, tokens.dtype)

        def compute_output_shape(self, shape):
            return shape

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = DihedralFlip(name="dihedral_flip")(image)
    x = PixelScale(name="pixel_scale")(x)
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
    x = layers.GlobalAveragePooling1D()(x)   # the mean over the 64 output tokens
    out = layers.Dense(30, activation="sigmoid", dtype="float32", name="answers")(x)
    return keras.Model(image, out, name="patch_encoder")


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    from keras import ops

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
    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    split = ctx.train_split()
    feeder = Feeder(split)
    model = build_encoder()
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
    stop_before = 25 if ctx.train_seconds >= 300 else 12   # room for the prediction warm-up and the return
    try:
        while ctx.time_left() > stop_before:
            item = feeder.get(ctx, stop_before)
            if item is None:
                break
            x, y = item
            model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))
    finally:
        feeder.close()
    feeder.cache = None   # free the cache memory

    def predict_block(x):
        n = len(x)
        if n < PREDICT_BATCH:   # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.uint8)])
        p = np.asarray(model.predict_on_batch(dihedral_views(x)), dtype=np.float64)
        return p.reshape(8, PREDICT_BATCH, 30).mean(axis=0)[:n]

    def predict(images):
        x = np.stack([view(im) for im in images])
        out = [predict_block(x[lo:lo + PREDICT_BATCH]) for lo in range(0, len(x), PREDICT_BATCH)]
        return np.clip(np.concatenate(out, axis=0), 0.0, 1.0)

    predict_block(np.zeros((1, VIEW, VIEW, 3), np.uint8))   # compile the prediction step inside the budget
    return {"predict": predict, "model": model}
