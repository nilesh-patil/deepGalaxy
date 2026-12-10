"""The best file (candidate d7eb6ceb3b44) with ONE change: how the answer is trained. Each vote fraction is
treated as a measurement whose noise is known from its vote count.

The sequence, the network, the output (30 sigmoids), the augmentation, the cache pipeline, the bf16 recipe and
the 8-view test-time mean are unchanged.

Why: a vote fraction from N volunteers is a noisy measurement of the true fraction p, with variance
p(1-p)/N. Down the tree N is tiny (median 2 for bulge-shape, 4 for the spiral questions, 6 for bar / bulge
size), so in plain masked MSE those cells mostly feed the network label noise, and the training loss ends close
to the validation loss: the network is starved of signal and steps. The minimiser of a weighted squared error
is still the conditional mean of the target for any positive weight that does not depend on the label. So
weighting does not bias the answer toward any value. It only changes how much gradient noise each cell brings
and where the small network spends its capacity.

What changes: the loss is sum_cells w * (prediction - fraction)^2 / sum_cells w over asked cells, with
w = N_q / (N_q + 4) and N_q the number of volunteers who answered that cell's question for that galaxy
(from ctx.train_split().votes). This approximates inverse total variance (label noise ~ 1/N plus a model
error floor). Typical weights: 0.91 for smooth-or-featured (43 votes), 0.6 for disk-edge-on (6-8), 0.5 for the
spiral questions (4), 0.33 for bulge-shape (2). The targets passed to the loss are the 30 fractions followed by
the 30 per-cell vote counts.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file with the answer trained as noisy measurements: squared error of every cell weighted by N/(N+4), N the vote count of its question, so few-vote cells add less label noise"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "vote-count-weighted mean squared error on the vote fractions of asked questions, weight N/(N+4) per cell with N the votes of its question, normalised by the summed weights"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly rotated by a multiple of 90 deg and mirrored in training, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; squared error against the vote fractions weighted per cell by N/(N+4) from the vote count of its question"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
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
N_ANSWERS = 30
VOTE_SOFTNESS = 4.0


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
    from keras import layers

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)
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
    out = layers.Dense(n_outputs, activation=output_activation, dtype="float32", name="answers")(x)
    return keras.Model(image, out, name="patch_encoder")


def vote_weighted_mse(y_true, y_pred):
    """y_true: (B, 60) = the 30 vote fractions (NaN where unasked) followed by the 30 per-cell vote counts."""
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    y_true = ops.cast(y_true, "float32")
    t = y_true[:, :N_ANSWERS]
    nv = y_true[:, N_ANSWERS:]
    mask = ops.logical_and(ops.isfinite(t), nv > 0.0)
    w = ops.where(mask, nv / (nv + VOTE_SOFTNESS), 0.0)
    diff = ops.where(mask, y_pred - ops.where(mask, t, 0.0), 0.0)
    return ops.sum(w * diff ** 2) / ops.maximum(ops.sum(w), 1e-3)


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
    fractions = np.asarray(split.targets, dtype=np.float32)
    votes = np.asarray(split.votes, dtype=np.float32)
    q_of_answer = np.concatenate([np.full(len(a), q) for q, a in enumerate(ctx.questions.values())]).astype(int)
    cell_votes = votes[:, q_of_answer]
    targets = np.ascontiguousarray(np.concatenate([fractions, cell_votes], axis=1).astype(np.float32))
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_encoder(N_ANSWERS, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=vote_weighted_mse)
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    def fit(x, y):
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)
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
            ready = queue.Queue(maxsize=12)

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

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, N_ANSWERS).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
