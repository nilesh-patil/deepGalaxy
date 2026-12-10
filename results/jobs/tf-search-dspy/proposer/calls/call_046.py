"""The best file whose source we have (candidate 80cf30826068: shifted patch tokens, dihedral augmentation, uint8
view cache, bf16 mixed precision, uint8 batches, 8-view test-time mean) with ONE change: how a galaxy becomes
the training sequence. Tokens are dropped during training.

Why: every gain so far came from pushing more images through the same wall-clock time. The network ends with a
training loss near its validation loss, so it is short of steps, not overfitting. Shifted patch tokens helped
but slowed the bf16 pipeline from about 7.4k to 5.3k images per second. Only the GPU work changed there, so the
GPU sets the pace of that file. A shorter training sequence makes each image cheaper.

What changes:
  * the 64 shifted-patch tokens are cut as before (a parameter-free layer). In training a weightless gather
    layer keeps 48 of them before the layer norm and the linear projection: all 36 tokens of the inner 6x6
    block, where the galaxy is, plus 12 tokens drawn at random per image from the 28 tokens of the outer ring,
    which is mostly sky. The patch projection, the blocks and the attention run on 48 tokens, about 3/4 of the
    work. The inner block and the ring are each mapped onto themselves by every dihedral transform, so the
    augmentation is unchanged.
  * the learned position of every kept token is gathered from the same 64-entry table, so a token keeps its
    place in the image.
  * in the last 12% of the budget the model trains on all 64 tokens (as in arXiv:2212.00794, unmasked tuning
    at the end). Test time also uses all 64 tokens. So the network is not first met with the full sequence at
    test.
The network, the answer (30 sigmoids, masked MSE), the cache pipeline, the bf16 recipe and the 8-view
test-time mean are unchanged.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best shifted-patch file with token dropping in training: keep the 36 inner tokens + 12 random of the 28 outer-ring tokens (48 of 64) for cheaper steps, all 64 tokens in the last 12% of the budget and at test"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB), random dihedral transform, plus 4 copies shifted 8 px diagonally (15 channels), 8x8 grid of 16 px patches, layer norm + one linear map, learned positions; training keeps the 36 inner + 12 random of 28 outer-ring tokens (48), all 64 in the last 12% and at test"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values (all 64 tokens) averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
SHIFT = PATCH // 2
N_COPIES = 5
PATCH_DIM = PATCH * PATCH * 3 * N_COPIES
RING_KEEP = 12
FULL_FROM = 0.88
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
SAMPLER_THREADS = 5

INNER = np.array([r * GRID + c for r in range(1, GRID - 1) for c in range(1, GRID - 1)], dtype=np.int32)
OUTER = np.array([i for i in range(N_TOKENS) if i not in set(INNER.tolist())], dtype=np.int32)


def keep_indices(rng, b):
    """(b, 48) int32 token indices: the inner block plus RING_KEEP random outer-ring tokens per image."""
    keys = rng.random((b, len(OUTER)))
    pick = np.argpartition(keys, RING_KEEP, axis=1)[:, :RING_KEEP]
    inner = np.broadcast_to(INNER, (b, len(INNER)))
    return np.ascontiguousarray(np.concatenate([inner, OUTER[pick]], axis=1).astype(np.int32))


def all_indices(b):
    return np.ascontiguousarray(np.broadcast_to(np.arange(N_TOKENS, dtype=np.int32), (b, N_TOKENS)))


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

    class ShiftedPatches(layers.Layer):
        """Image + 4 diagonal half-patch shifts (zero filled), cut into flattened 16 px patches. No weights."""

        def call(self, image):
            s, v = SHIFT, VIEW
            p = ops.pad(image, [[0, 0], [s, s], [s, s], [0, 0]])
            copies = [
                p[:, s:s + v, s:s + v, :],
                p[:, 0:v, 0:v, :],
                p[:, 0:v, 2 * s:2 * s + v, :],
                p[:, 2 * s:2 * s + v, 0:v, :],
                p[:, 2 * s:2 * s + v, 2 * s:2 * s + v, :],
            ]
            x = ops.concatenate(copies, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, 3 * N_COPIES))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, N_TOKENS, PATCH_DIM))

    class TokenGather(layers.Layer):
        """Keeps the tokens listed in an index input: [(B, 64, D), (B, K)] -> (B, K, D). No weights."""

        def call(self, inputs):
            patches, keep = inputs
            shape = ops.shape(patches)
            b, n, d = shape[0], shape[1], shape[2]
            flat = ops.reshape(patches, (-1, d))
            offsets = ops.reshape(ops.arange(b, dtype="int32") * n, (-1, 1))
            return ops.take(flat, ops.cast(keep, "int32") + offsets, axis=0)

        def compute_output_shape(self, input_shape):
            patches_shape, keep_shape = input_shape
            return (patches_shape[0], keep_shape[1], patches_shape[2])

    class AddPositions(layers.Layer):
        """One learned vector per grid position (64), gathered for the kept tokens and added to them."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_TOKENS, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, keep = inputs
            pos = ops.take(self.table, ops.cast(keep, "int32"), axis=0)
            return tokens + ops.cast(pos, tokens.dtype)

        def compute_output_shape(self, input_shape):
            return input_shape[0]

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patches")(x)
    x = TokenGather(name="token_gather")([x, keep])
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
    x = AddPositions(name="positions")([x, keep])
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
    out = layers.Dense(n_outputs, activation=output_activation, dtype="float32", name="answers")(x)
    return keras.Model([image, keep], out, name="dropped_shifted_patch_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.config.set_dtype_policy("mixed_bfloat16")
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
    full_train_idx = all_indices(BATCH)

    def fit(x, keep, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        if done >= FULL_FROM:
            keep = full_train_idx
        model.optimizer.learning_rate.assign(rate(done))
        model.reset_metrics()
        logs = model.train_on_batch([x, keep], y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))

    stop = threading.Event()
    threads = []
    try:
        rng = np.random.default_rng(0)
        order = rng.permutation(n)
        chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
        pending, nxt = deque(), 0
        while ctx.time_left() > stop_before and (pending or nxt < len(chunks)):
            while len(pending) < 24 and nxt < len(chunks):
                pending.append(pool.apply_async(_load_and_store, (chunks[nxt],)))
                nxt += 1
            rows, x = pending.popleft().get()
            if len(rows) == BATCH:
                fit(augment(x, rng), keep_indices(rng, BATCH), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=12)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    x = augment(np.asarray(cache[rows]), r)
                    item = (x, keep_indices(r, BATCH), targets[rows])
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
                    x, keep, y = ready.get(timeout=1.0)
                except queue.Empty:
                    continue
                fit(x, keep, y)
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

    predict_idx = all_indices(N_VIEWS * PREDICT_BATCH)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch([x, predict_idx]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
