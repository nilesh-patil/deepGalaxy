"""The best file (rung 0 with dihedral augmentation) with ONE change: how a galaxy becomes a sequence.

The network, the answer (30 sigmoids, masked MSE), the dihedral augmentation, the recipe and the 8-view
test-time mean are those of candidate 77cfa9d4bbec.

What changes: the earlier files see only the central 256 px at half resolution. That loses the fine detail
at the core, where bars, bulges and the inner arms are. It also loses the outskirts of large galaxies. Here
the sequence is a foveated set of 16 x 16 x 3 patches at three scales, all centred on the galaxy, that tile
the central 384 px without overlap:
  * core: the central 128 px at full resolution, an 8 x 8 grid: 64 tokens (16 px of the original each)
  * middle ring: the central 256 px at half resolution (8 x 8 grid of 32 px cells) minus its central
    4 x 4 cells (which are the core): 48 tokens
  * outer ring: the central 384 px at quarter resolution (6 x 6 grid of 64 px cells) minus its central
    4 x 4 cells: 20 tokens
132 tokens in all, outer ring first, core last. Every token is a flattened 768-number patch, and ONE linear
map (a Dense layer on the flattened patches) takes it to the model width. A learned position vector per
token says both where the token is and at which scale. Resampling uses PIL's 2x2 / 4x4 block average in the
loader processes. The dihedral transform is applied to each centred scale before cutting, so the grids stay
aligned and centred.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "the best file with foveated multi-scale tokens: central 128 px at full resolution, a ring at half and a ring at quarter resolution out to 384 px, 132 patch tokens of 16x16x3"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 384
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "foveated 16 px patches tiling the central 384 px: 64 from the central 128 px at full resolution, 48 from a ring out to 256 px at half resolution, 20 from a ring out to 384 px at quarter resolution; one linear embedding, learned positions; random dihedral transform in training"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 132 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 132
SEQUENCE_LENGTH = 132

PATCH = 16
PATCH_DIM = PATCH * PATCH * 3
N_TOKENS = 132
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


def _centre(a, side):
    lo = (a.shape[0] - side) // 2
    return a[lo:lo + side, lo:lo + side, :3]


def scales(img):
    """The three centred views of one 424 px image: full-res 128 px, half-res 128 px, quarter-res 96 px."""
    full = _centre(np.asarray(img), 128)               # original px 148..276
    half = _centre(np.asarray(img.reduce(2)), 128)     # 212 px -> original px 84..340
    quarter = _centre(np.asarray(img.reduce(4)), 96)   # 106 px -> original px 20..404
    return full, half, quarter


def dihedral(v, k):
    v = np.rot90(v, k % 4, axes=(0, 1))
    if k >= 4:
        v = v[:, ::-1]
    return v


def _grid(a):
    g = a.shape[0] // PATCH
    return np.ascontiguousarray(a).reshape(g, PATCH, g, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(g, g, PATCH_DIM)


def _ring(a, lo, hi):
    p = _grid(a)
    keep = np.ones(p.shape[:2], bool)
    keep[lo:hi, lo:hi] = False
    return p[keep]


def tokens(sc, k):
    """(132, 768) uint8 tokens of the dihedral view k of the three scales."""
    full, half, quarter = (dihedral(s, k) for s in sc)
    return np.concatenate([_ring(quarter, 1, 5), _ring(half, 2, 6), _grid(full).reshape(-1, PATCH_DIM)])


_SPLIT = None
_RNG = None


def _init_worker(split):
    global _SPLIT, _RNG
    _SPLIT = split
    _RNG = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))


def _load_batch(rows):
    ks = _RNG.integers(0, N_VIEWS, size=len(rows))
    x = np.stack([tokens(scales(_SPLIT.image(int(i))), int(k)) for i, k in zip(rows, ks)])
    return x, _SPLIT.targets[rows]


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
            pending.append(pool.apply_async(_load_batch, (next(source),)))
        yield pending.popleft().get()


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers

    class AddPositions(layers.Layer):
        """One learned vector per token (position and scale), added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    patches = keras.Input((N_TOKENS, PATCH_DIM), name="patches")
    x = layers.Rescaling(1.0 / 255.0)(patches)
    x = layers.Dense(WIDTH, name="patch_projection")(x)   # one linear map of every flattened 16x16x3 patch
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
    return keras.Model(patches, out, name="foveated_encoder")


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
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        x, y = next(feed)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        n = len(images)
        x = np.zeros((N_VIEWS, PREDICT_BATCH, N_TOKENS, PATCH_DIM), np.float32)
        for i, im in enumerate(images):
            sc = scales(im)
            for k in range(N_VIEWS):
                x[k, i] = tokens(sc, k)
        out = np.asarray(model.predict_on_batch(x.reshape(-1, N_TOKENS, PATCH_DIM)), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:n], 0.0, 1.0)

    return {"predict": predict, "model": model}
