"""Random token dropping on top of the best file's sequence.

Base (80cf30826068, rebuilt here): the 424 px jpeg is decoded in full and block averaged 2x2 (212 px). The
central 128 px are kept, which is the central 256 px at half resolution, three bands, uint8. Shifted patch
tokenisation: the view is concatenated with 4 copies shifted 8 px along the diagonals (zero fill, 15
channels) and cut into an 8x8 grid of 16 px patches of 3840 numbers. Then LayerNorm and ONE Dense projection
(the single patch projection), learned positions, 6 pre-norm blocks of width 192 (3 heads, MLP 768), a mean
over the output tokens and 30 sigmoids with masked MSE. Recipe: AdamW (wd 0.05), 5% warm-up to 5e-4 then a
cosine to zero, batch 128, mixed bfloat16 with the answer layer and loss in float32. Data: a uint8 memmap
view cache is written by 7 spawn workers in the first pass, then 5 sampler threads draw random batches from
it, with a random dihedral transform per image. Prediction is the mean of the 8 dihedral views.

THE ONE CHANGE (tokenisation): during training every image keeps a random 48 of its 64 patch tokens.
The drop happens before the patch projection, and the position code of each kept token is gathered with it.
At prediction all 64 tokens are used.

Why this should help a data- and time-starved model: at these budgets throughput dominates. The projection
(3840 -> 192 per token), the MLPs and the attention all shrink, by about 25%, 25% and 44%. That should give
roughly 20-30% more images per second once the cache is built. Hiding a quarter of the galaxy also works as a
strong, cheap augmentation, the way masked training does. The model cannot lean on any single patch, and it
sees a differently masked galaxy each time it revisits one. The read-out is a mean over tokens, so a mean over
48 random tokens is an unbiased stand-in for the mean over 64, and the train/predict mismatch stays small.
Expected speed cost: negative (faster). The first pass is still bound by jpeg decoding.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading

import numpy as np

IDEA = "random token dropping in training: each image keeps a random 48 of its 64 shifted-patch tokens (dropped before the projection, positions gathered with them), all 64 at prediction; faster steps plus a masking regulariser"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB uint8) plus 4 copies shifted 8 px diagonally (15 channels), 8x8 grid of 16 px patches, LayerNorm + one Dense projection, learned positions; in training a random 48 of the 64 tokens are kept per image, at prediction all 64"
FORMULATION_OUTPUT = "30 independent sigmoid outputs read from the mean of the output tokens; masked MSE against the vote fractions; random dihedral augmentation"
OUTPUT_RULE = "mean over the 8 dihedral views of the 30 sigmoid values, clipped to 0..1; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH      # 8
N_TOKENS = GRID * GRID    # 64
KEEP = 48                 # tokens kept per image in training
SHIFT = 8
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
SAMPLERS = 5


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(x, ks):
    """Apply dihedral element ks[i] (0..7) to image x[i]; x is (n, H, W, C)."""
    out = np.empty_like(x)
    for t in range(8):
        sel = np.nonzero(ks == t)[0]
        if len(sel) == 0:
            continue
        v = x[sel]
        if t >= 4:
            v = v[:, :, ::-1]
        out[sel] = np.rot90(v, t % 4, axes=(1, 2))
    return out


# --- loader processes: decode a chunk of rows and write their views into the shared cache ---
_SPLIT = None
_CACHE = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, VIEW, VIEW, 3))


def _write_chunk(task):
    i, rows = task
    _CACHE[rows] = np.stack([view(_SPLIT.image(int(r))) for r in rows])
    return i


def _sampler(cache, targets, out_q, stop, seed):
    rng = np.random.default_rng(seed)
    n = len(targets)
    while not stop.is_set():
        rows = np.sort(rng.integers(0, n, BATCH))
        x = dihedral(np.asarray(cache[rows]), rng.integers(0, 8, BATCH))
        y = targets[rows]
        while not stop.is_set():
            try:
                out_q.put((x, y), timeout=0.5)
                break
            except queue.Full:
                continue


def cache_path(n):
    need = n * VIEW * VIEW * 3 + (2 << 30)
    for d in (os.getcwd(), tempfile.gettempdir()):
        try:
            if os.access(d, os.W_OK) and shutil.disk_usage(d).free > need:
                return os.path.join(d, "view_cache_%d.u8" % os.getpid())
        except OSError:
            continue
    return os.path.join(tempfile.gettempdir(), "view_cache_%d.u8" % os.getpid())


def build_model():
    import keras
    from keras import layers, ops

    class ShiftedPatchTokens(layers.Layer):
        """Parameter-free: the view plus 4 diagonal 8 px shifts (15 channels), cut into flattened 16 px patches."""

        def call(self, x):
            s, e = SHIFT, 2 * SHIFT
            p = ops.pad(x, [[0, 0], [s, s], [s, s], [0, 0]])
            parts = [x, p[:, :VIEW, :VIEW, :], p[:, e:e + VIEW, e:e + VIEW, :],
                     p[:, :VIEW, e:e + VIEW, :], p[:, e:e + VIEW, :VIEW, :]]
            x = ops.concatenate(parts, axis=-1)
            c = 15
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, c))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, N_TOKENS, PATCH * PATCH * c))

        def compute_output_shape(self, shape):
            return (shape[0], N_TOKENS, PATCH * PATCH * 15)

    class DropTokens(layers.Layer):
        """In training keep a random ``keep`` of the tokens per image; otherwise keep all. Also returns their indices."""

        def __init__(self, keep, **kw):
            super().__init__(**kw)
            self.keep = keep
            self.seed_generator = keras.random.SeedGenerator(1)

        def call(self, x, training=None):
            n, c = x.shape[1], x.shape[2]
            b = ops.shape(x)[0]
            if training:
                noise = keras.random.uniform((b, n), seed=self.seed_generator, dtype="float32")
                idx = ops.cast(ops.argsort(noise, axis=-1)[:, :self.keep], "int32")
                k = self.keep
            else:
                idx = ops.broadcast_to(ops.arange(n, dtype="int32")[None, :], (b, n))
                k = n
            gather = ops.broadcast_to(idx[:, :, None], (b, k, c))
            return ops.take_along_axis(x, gather, axis=1), idx

        def compute_output_spec(self, x, training=None):
            return (keras.KerasTensor((x.shape[0], None, x.shape[2]), dtype=x.dtype),
                    keras.KerasTensor((x.shape[0], None), dtype="int32"))

    class AddPositions(layers.Layer):
        """One learned vector per grid position, gathered at the indices of the kept tokens."""

        def __init__(self, n, **kw):
            super().__init__(**kw)
            self.n = n

        def build(self, input_shape):
            self.table = self.add_weight(shape=(self.n, input_shape[0][-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, idx = inputs
            pos = ops.take(self.table, idx, axis=0)
            return tokens + ops.cast(pos, tokens.dtype)

        def compute_output_shape(self, input_shape):
            return input_shape[0]

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatchTokens(name="shifted_patch_tokens")(x)
    x, idx = DropTokens(KEEP, name="drop_tokens")(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
    x = AddPositions(N_TOKENS, name="positions")([x, idx])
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
    out = layers.Dense(30, activation="sigmoid", dtype="float32", name="answers")(x)
    return keras.Model(image, out, name="token_drop_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    y_true = ops.cast(y_true, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    stop_before = 15.0 if ctx.train_seconds >= 300 else 5.0

    path = cache_path(n)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))
    order = np.random.default_rng(0).permutation(n)
    n_chunks = -(-n // BATCH)
    order = np.concatenate([order, order[:n_chunks * BATCH - n]])
    chunks = order.reshape(n_chunks, BATCH)
    done_iter = pool.imap_unordered(_write_chunk, ((i, chunks[i]) for i in range(n_chunks)), chunksize=1)

    stop = threading.Event()
    threads = []
    try:
        import keras

        keras.utils.set_random_seed(0)
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
        model = build_model()
        model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                      loss=masked_mse)

        def fit(x, y):
            model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))

        # first pass: train on each chunk as soon as the workers have written it into the cache
        rng = np.random.default_rng(1)
        received = 0
        while received < n_chunks and ctx.time_left() > stop_before:
            try:
                i = done_iter.next(timeout=1.0)
            except multiprocessing.TimeoutError:
                continue
            received += 1
            rows = np.sort(chunks[i])
            x = dihedral(np.asarray(cache[rows]), rng.integers(0, 8, BATCH))
            fit(x, targets[rows])
        pool.terminate()

        # afterwards: sampler threads draw random augmented batches from the finished cache
        if received == n_chunks and ctx.time_left() > stop_before:
            q = queue.Queue(maxsize=16)
            for k in range(SAMPLERS):
                t = threading.Thread(target=_sampler, args=(cache, targets, q, stop, 100 + k), daemon=True)
                t.start()
                threads.append(t)
            while ctx.time_left() > stop_before:
                try:
                    x, y = q.get(timeout=1.0)
                except queue.Empty:
                    continue
                fit(x, y)
    finally:
        stop.set()
        pool.terminate()
        for t in threads:
            t.join(timeout=2.0)
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    def predict(images):
        v = np.stack([view(im) for im in images])
        k = len(v)
        if k < PREDICT_BATCH:
            v = np.concatenate([v, np.zeros((PREDICT_BATCH - k,) + v.shape[1:], np.uint8)])
        views = np.concatenate([dihedral(v, np.full(PREDICT_BATCH, t)) for t in range(8)])
        out = np.asarray(model.predict_on_batch(views), dtype=np.float64).reshape(8, PREDICT_BATCH, 30).mean(0)
        return np.clip(out[:k], 0.0, 1.0)

    return {"predict": predict, "model": model}
