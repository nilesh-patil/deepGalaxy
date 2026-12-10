"""The answer posed along the decision tree, on top of deep supervision. One change against candidate
b85842e8db9e: the training target.

The scored targets are conditional fractions. A deep question is answered only by the volunteers who
reached it: 2 to 6 votes, and none at all for about half of the galaxies. Under the masked MSE its
outputs learn from few, very noisy cells, and they never hear about the galaxies that did not lead there.
Each question is also trained in isolation from the tree above it.

Here every head (the final one and the two intermediate ones after blocks 2 and 4) keeps its 30 sigmoid
outputs, the conditional fractions, still trained with the masked MSE. In the loss, those outputs are
also multiplied down the tree into 30 path fractions (each answer times its parent answers):
  smooth-or-featured, something-odd            path = conditional
  how-rounded                                  x smooth
  disk-edge-on                                 x featured
  bulge-shape                                  x featured x edge-on yes
  has-spiral-arms, bar, bulge-size             x featured x edge-on no
  spiral-winding, spiral-arm-count             x featured x edge-on no x spiral yes
The same product of the volunteers' conditional fractions (unasked = 0) is the path target. It is
computed inside the loss from the same target array, and every galaxy has one. The path term is an MSE
over the 25 non-root cells, weight 1, added to each head's conditional masked MSE.

What changes:
  * a deep question's gradient is scaled by how many volunteers really went that way;
  * the upper answers learn from the lower ones (a galaxy with clear spiral votes pushes "featured" up).
The same posing alone (255e4f6d6ec2) tied its base within noise and raised the answer correlation. Here
it is put on the deep-supervised file, where the lower blocks receive it too.
Prediction: the 30 conditional sigmoids of the final head, as before. Tokens, network and recipe are
exactly b85842e8db9e.
"""

import functools
import multiprocessing
from collections import deque

import numpy as np

IDEA = "answer posed along the decision tree on a deep-supervised network: every head's 30 conditional sigmoids are also multiplied down the tree into path fractions, trained with a dense MSE against the volunteers' path fractions (unasked = 0) for every galaxy, besides the masked MSE on conditionals"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "per head: masked MSE on conditional vote fractions of asked questions + 1.0 x MSE on the 25 non-root path fractions (products down the tree, unasked = 0) for every galaxy; final head + 0.3 x each of the heads after blocks 2 and 4"
FORMULATION_INPUT = "half-res image resampled to a log-polar grid on the galaxy centre (64 log radii 1.5..64 px x 128 angles, RGB/255), stacked with 4 half-cell-shifted copies (angle +-4 cyclic, radius +-4) = 15 channels, cut into 8x8 cells = 8 bands x 16 sectors = 128 tokens; positions: learned per band + learned attention bias on (query band, key band, cyclic sector offset)"
FORMULATION_OUTPUT = "30 conditional sigmoid outputs from the mean of the 128 output tokens of block 6 (plus auxiliary heads after blocks 2 and 4); in the loss each head's outputs are also multiplied down the decision tree into path fractions; masked MSE on conditionals + dense MSE on path fractions"
OUTPUT_RULE = "the 30 conditional sigmoid values of the final head (last 30 of the 90 outputs) are the 30 vote fractions as they are (clipped to 0..1); path fractions and intermediate heads are only trained, not returned; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 128
SEQUENCE_LENGTH = 128

LP_ROWS = 64
LP_COLS = 128
R_MIN = 1.5
R_MAX = 64.0
CELL = 8
SHIFT = CELL // 2
N_BANDS = LP_ROWS // CELL      # 8
N_SECTORS = LP_COLS // CELL    # 16
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
WORKERS = 7
AUX_AFTER = (1, 3)       # block indices (0-based): after blocks 2 and 4
AUX_WEIGHT = 0.3
PATH_WEIGHT = 1.0
EXPECTED_ANSWERS = [3, 2, 2, 2, 4, 2, 3, 3, 3, 6]
# answer columns: smooth-or-featured 0..2 (smooth, featured, artifact), disk-edge-on 3..4 (yes, no),
# has-spiral-arms 5..6 (yes, no), bar 7..8, bulge-size 9..12, something-odd 13..14, how-rounded 15..17,
# bulge-shape 18..20, spiral-winding 21..23, spiral-arm-count 24..29
NON_ROOT = np.ones((1, 30), np.float32)
NON_ROOT[0, [0, 1, 2, 13, 14]] = 0.0


def tree_paths(c, cat):
    """(B, 30) conditional fractions -> (B, 30) path fractions, in the same column order."""
    root = c[:, 0:3]
    edge = c[:, 3:5] * c[:, 1:2]
    middle = c[:, 5:13] * edge[:, 1:2]
    odd = c[:, 13:15]
    rounded = c[:, 15:18] * c[:, 0:1]
    bulge_shape = c[:, 18:21] * edge[:, 0:1]
    spiral = c[:, 21:30] * middle[:, 0:1]
    return cat([root, edge, middle, odd, rounded, bulge_shape, spiral], axis=1)


@functools.lru_cache(maxsize=4)
def _grid(side):
    c = (side - 1) / 2.0
    r = R_MIN * (R_MAX / R_MIN) ** (np.arange(LP_ROWS) / (LP_ROWS - 1))
    th = 2.0 * np.pi * np.arange(LP_COLS) / LP_COLS
    y = c + r[:, None] * np.sin(th)[None, :]
    x = c + r[:, None] * np.cos(th)[None, :]
    y0 = np.clip(np.floor(y).astype(np.int64), 0, side - 2)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, side - 2)
    wy = (y - y0).astype(np.float32)[..., None]
    wx = (x - x0).astype(np.float32)[..., None]
    return y0, x0, wy, wx


def view(img):
    """The log-polar view of one 424 px image as a (64, 128, 3) uint8 array: rows = radius, columns = angle."""
    half = np.asarray(img.reduce(2), dtype=np.float32)[:, :, :3]
    y0, x0, wy, wx = _grid(half.shape[0])
    a = half[y0, x0]
    b = half[y0, x0 + 1]
    c = half[y0 + 1, x0]
    d = half[y0 + 1, x0 + 1]
    out = (1.0 - wy) * ((1.0 - wx) * a + wx * b) + wy * ((1.0 - wx) * c + wx * d)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    return np.stack([view(_SPLIT.image(int(i))) for i in rows]), _SPLIT.targets[rows]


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
    from keras import layers, ops

    class ShiftedCopies(layers.Layer):
        """(B, 64, 128, C) -> (B, 64, 128, 5C): the view, rolled +-SHIFT along the angle (cyclic) and
        shifted +-SHIFT along the radius (edge row repeated). Plain array operations, no weights."""

        def call(self, x):
            s = SHIFT
            ang_plus = ops.roll(x, s, axis=2)
            ang_minus = ops.roll(x, -s, axis=2)
            rad_out = ops.concatenate([ops.repeat(x[:, :1], s, axis=1), x[:, :-s]], axis=1)
            rad_in = ops.concatenate([x[:, s:], ops.repeat(x[:, -1:], s, axis=1)], axis=1)
            return ops.concatenate([x, ang_plus, ang_minus, rad_out, rad_in], axis=-1)

        def compute_output_shape(self, shape):
            return tuple(shape[:-1]) + (shape[-1] * 5,)

    class RadialPositions(layers.Layer):
        """One learned vector per radial band, shared by the 16 sectors of that band."""

        def build(self, shape):
            self.table = self.add_weight(shape=(N_BANDS, shape[-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + ops.repeat(self.table, N_SECTORS, axis=0)[None]

    class CyclicRelativeAttention(layers.Layer):
        """Multi-head self-attention with a learned logit bias per head on
        (band of query, band of key, (sector of key - sector of query) mod N_SECTORS)."""

        def __init__(self, width, heads, **kwargs):
            super().__init__(**kwargs)
            self.width = width
            self.heads = heads
            self.head_dim = width // heads
            self.n_tokens = N_BANDS * N_SECTORS
            band = np.repeat(np.arange(N_BANDS), N_SECTORS)
            sector = np.tile(np.arange(N_SECTORS), N_BANDS)
            index = ((band[:, None] * N_BANDS + band[None, :]) * N_SECTORS
                     + (sector[None, :] - sector[:, None]) % N_SECTORS)
            self._bias_index = index.reshape(-1).astype(np.int32)

        def build(self, shape):
            w = self.width
            self.qkv_kernel = self.add_weight(shape=(w, 3 * w), initializer="glorot_uniform", name="qkv_kernel")
            self.qkv_bias = self.add_weight(shape=(3 * w,), initializer="zeros", name="qkv_bias")
            self.out_kernel = self.add_weight(shape=(w, w), initializer="glorot_uniform", name="out_kernel")
            self.out_bias = self.add_weight(shape=(w,), initializer="zeros", name="out_bias")
            self.bias_table = self.add_weight(shape=(self.heads, N_BANDS * N_BANDS * N_SECTORS),
                                              initializer="zeros", name="bias_table")

        def call(self, x):
            n, h, d = self.n_tokens, self.heads, self.head_dim
            qkv = ops.matmul(x, self.qkv_kernel) + self.qkv_bias
            qkv = ops.reshape(qkv, (-1, n, 3, h, d))
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            logits = ops.einsum("bihd,bjhd->bhij", q, k) * (1.0 / float(np.sqrt(d)))
            bias = ops.reshape(ops.take(self.bias_table, self._bias_index, axis=1), (1, h, n, n))
            attn = ops.softmax(logits + bias, axis=-1)
            out = ops.einsum("bhij,bjhd->bihd", attn, v)
            out = ops.reshape(out, (-1, n, self.width))
            return ops.matmul(out, self.out_kernel) + self.out_bias

        def compute_output_shape(self, shape):
            return shape

    def read_out(tokens, name):
        h = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_norm")(tokens)
        h = layers.GlobalAveragePooling1D(name=f"{name}_mean")(h)
        return layers.Dense(n_outputs, activation=output_activation, name=name)(h)

    image = keras.Input((LP_ROWS, LP_COLS, 3), name="log_polar_image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedCopies(name="shifted_copies")(x)
    x = layers.Conv2D(WIDTH, CELL, strides=CELL, padding="valid", name="patch_projection")(x)
    x = layers.Reshape((N_BANDS * N_SECTORS, WIDTH))(x)     # token n = band * 16 + sector
    x = RadialPositions(name="radial_positions")(x)
    heads_out = []
    for i in range(DEPTH):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = CyclicRelativeAttention(WIDTH, HEADS, name=f"cyclic_attention_{i}")(h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dense(MLP_UNITS, activation="gelu")(h)
        h = layers.Dense(WIDTH)(h)
        x = layers.Add()([x, h])
        if i in AUX_AFTER:
            heads_out.append(read_out(x, f"aux_answers_{i + 1}"))
    heads_out.append(read_out(x, "answers"))
    out = layers.Concatenate(axis=-1, name="all_heads")(heads_out)    # (B, 90): [block 2 | block 4 | final]
    return keras.Model(image, out, name="log_polar_tree_deep_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def make_loss(path_weight):
    def head_loss(y_true, y_pred):
        from keras import ops

        conditional = masked_mse(y_true, y_pred)
        filled = ops.where(ops.isfinite(y_true), y_true, 0.0)
        target_paths = tree_paths(filled, ops.concatenate)
        model_paths = tree_paths(y_pred, ops.concatenate)
        d = (model_paths - target_paths) * NON_ROOT
        path = ops.mean(d ** 2) * (30.0 / float(NON_ROOT.sum()))
        return conditional + path_weight * path

    def tree_deep_loss(y_true, y_pred):
        """y_true is the (B, 30) conditional targets tiled three times; the last 30 columns are the final head."""
        final = head_loss(y_true[:, 60:90], y_pred[:, 60:90])
        aux = head_loss(y_true[:, 0:30], y_pred[:, 0:30]) + head_loss(y_true[:, 30:60], y_pred[:, 30:60])
        return final + AUX_WEIGHT * aux

    return tree_deep_loss


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    layout_ok = [len(a) for a in ctx.questions.values()] == EXPECTED_ANSWERS
    path_weight = PATH_WEIGHT if layout_ok else 0.0
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))
    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=make_loss(path_weight))
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    while ctx.time_left() > stop_before:
        x, y = next(feed)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), np.tile(np.asarray(y, np.float32), (1, 3)),
                                    return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.float32)
        n = len(x)
        if n < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n, 60:90]
        return np.clip(out, 0.0, 1.0)

    return {"predict": predict, "model": model}
