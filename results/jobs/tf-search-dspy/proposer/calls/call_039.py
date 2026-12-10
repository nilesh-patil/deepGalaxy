"""The best file shown in full (candidate d7eb6ceb3b44: dihedral augmentation, uint8 view cache, bf16 mixed
precision, uint8 batches cast in the model, 8-view test-time mean) with ONE change: how a galaxy becomes a
sequence during training. Tokens are dropped at random.

The patches, the patch projection, the positions, the network body, the answer (30 sigmoids, masked MSE), the
augmentation, the cache pipeline, the optimiser and schedule, and the test-time mean are unchanged.

Why: every gain so far came from pushing more images through the network in the same wall-clock time. The
training loss ends near the validation MSE, so the network is short of steps, not overfitting. The 132-token
foveated run ran at about half the speed of the 64-token run, so the cost of a step follows the sequence
length. Patch dropout (arXiv:2212.00794) trains a ViT on a random subset of its patch tokens. Each step then
costs about half as much, and in most cases accuracy is hardly lost.

What changes:
  * Every image is still cut into the same 8x8 grid of 16 px patches. Each patch is projected linearly and its
    learned position is added. Then a random 32 of the 64 tokens are kept for every image, chosen anew for each
    image and each step. The kept positions are a second model input (int32 indices). A weightless layer
    gathers those tokens with a one-hot matrix product. The blocks and the mean pool see 32 tokens.
  * For the last 15% of the budget all 64 tokens are kept, in order, so the network ends its training on the
    sequence it sees at test. This compiles the training step once more, at the switch.
  * At test all 64 tokens are kept. Prediction is the 8-view dihedral mean, as before.
The patch tokens are the same ones as before, and so is the longest sequence: 64.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best bf16 file with random token dropping: each training image keeps a random 32 of its 64 patch tokens (positions added before the drop) for the first 85% of the budget, all 64 afterwards and at test"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB), random dihedral transform in training, 8x8 grid of 16 px patches, linear embedding, learned positions; in training a random 32 of 64 tokens per image are kept for the first 85% of the budget"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the kept output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "with all 64 tokens kept, the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
KEEP = 32
DROP_UNTIL = 0.85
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

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + ops.cast(self.table, tokens.dtype)

    class KeepTokens(layers.Layer):
        """Gather the tokens listed in an int32 (B, K) index input. A one-hot matrix product, no weights."""

        def call(self, inputs):
            x, keep = inputs
            sel = ops.cast(ops.one_hot(keep, N_TOKENS), x.dtype)
            return ops.einsum("bkn,bnd->bkd", sel, x)

        def compute_output_shape(self, shapes):
            return (shapes[0][0], shapes[1][1], shapes[0][2])

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)
    x = layers.Reshape((N_TOKENS, WIDTH))(x)
    x = AddPositions(name="positions")(x)
    x = KeepTokens(name="keep_tokens")([x, keep])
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
    return keras.Model([image, keep], out, name="token_drop_encoder")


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

    keep_rng = np.random.default_rng(7)
    all_tokens = np.tile(np.arange(N_TOKENS, dtype=np.int32), (BATCH, 1))

    def fit(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        if done < DROP_UNTIL:
            keep = np.argsort(keep_rng.random((len(x), N_TOKENS)), axis=1)[:, :KEEP].astype(np.int32)
        else:
            keep = all_tokens[:len(x)]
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
                fit(augment(x, rng), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=16)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    x = augment(np.asarray(cache[rows]), r)
                    item = (x, targets[rows])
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
                    x, y = ready.get(timeout=1.0)
                except queue.Empty:
                    continue
                fit(x, y)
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

    full_keep = np.tile(np.arange(N_TOKENS, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, 1))

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch([x, full_keep]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
