"""Dihedral consistency: one change against rung 0 (patch_sigmoid), namely an auxiliary objective trained
jointly with the main loss.

Everything about the sequence, the network and the answer is rung 0:
  * the central 256 px at half resolution (128 px), 8 x 8 grid of 16 px patches, linear embedding,
    learned positions
  * 6 pre-norm blocks of width 192, mean over the 64 tokens, 30 sigmoid outputs
  * the main loss is the masked MSE on the original (untransformed) view, exactly as in rung 0
  * AdamW 0.05, warm-up to 5e-4 over 5% then a cosine to zero, 128 galaxies per step, float32

What is added: every galaxy of the batch also goes through the network as a second view. That view is
one of the 7 non-identity elements of the dihedral group of the square: rotations by 90/180/270 degrees
and flips, drawn at random per galaxy in the loader processes. The crop is centred, so the transforms act
about the galaxy centre. The auxiliary loss is the mean squared difference between the 30 outputs of the
original view and the 30 outputs of the transformed view, with weight 1 and gradients through both
branches. No label is applied to the transformed view.

Why: a galaxy has no preferred orientation, but a transformer trained from random weights has no
built-in reason to answer alike for a rotated galaxy. The consistency term teaches that invariance from
the images themselves, at the cost of a second forward and backward pass per galaxy. The loader still
decodes 128 jpegs per step.

Output rule: unchanged, the 30 sigmoids of the original view. There is no test-time augmentation.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "rung 0 plus a joint auxiliary loss: outputs of the original view and of a random rot90/flip view of the same galaxy must agree (MSE, weight 1); labels only on the original view"
CATEGORY = "auxiliary objective"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "masked MSE on the vote fractions of asked questions (original view) + 1.0 x MSE between the 30 outputs of the original and of a random dihedral view"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255) cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs read from the mean of the 64 output tokens; masked MSE against the vote fractions, plus a dihedral-consistency term between two views of each galaxy"
OUTPUT_RULE = "the 30 sigmoid values of the untransformed view are the 30 vote fractions as they are; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128            # galaxies per step; the network sees 2 x BATCH views
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
WORKERS = 7
CONSISTENCY_WEIGHT = 1.0


def view(img):
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(a, k):
    """Element k (0..7) of the dihedral group of the square applied to an (H, W, C) array."""
    if k >= 4:
        a = a[:, ::-1]
    return np.ascontiguousarray(np.rot90(a, k % 4))


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows, seed):
    rng = np.random.default_rng(seed)
    orig = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    ks = rng.integers(1, 8, size=len(rows))     # never the identity
    other = np.stack([dihedral(o, int(k)) for o, k in zip(orig, ks)])
    return np.concatenate([orig, other]), _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=24):
    rng = np.random.default_rng(0)
    pending = deque()

    def rows():
        while True:
            order = rng.permutation(n_rows)
            for lo in range(0, n_rows - BATCH + 1, BATCH):
                yield order[lo:lo + BATCH]

    source = rows()
    while True:
        while len(pending) < ahead:
            pending.append(pool.apply_async(_load_batch, (next(source), int(rng.integers(1 << 31)))))
        yield pending.popleft().get()


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers

    class AddPositions(layers.Layer):
        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((VIEW, VIEW, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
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
    return keras.Model(image, out, name="patch_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def label_plus_consistency(y_true, y_pred):
    """First half of the batch: original views (labelled). Second half: the same galaxies transformed."""
    from keras import ops

    b = y_pred.shape[0] // 2
    p, q = y_pred[:b], y_pred[b:]
    label = masked_mse(y_true[:b], p)
    consistency = ops.mean((p - q) ** 2)
    return label + CONSISTENCY_WEIGHT * consistency


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=label_plus_consistency)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        x, t = next(feed)
        y = np.concatenate([t, t])          # same shape as the 2 x BATCH views; only the first half is used as labels
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(t), float(logs["loss"]))   # galaxies decoded this step (each seen as two views)
    pool.terminate()

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.float32)
        n = len(x)
        if n < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
        return np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n]

    return {"predict": predict, "model": model}
