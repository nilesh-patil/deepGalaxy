"""The best file (candidate 2afd62221ffb: dihedral augmentation, uint8 view cache, 8-view test mean) with ONE
change: how the answer is posed and read out.

The sequence, the network body, the augmentation, the cache pipeline, the recipe and the 8-view test-time mean
are unchanged.

What changes: the best file reads all 30 answers from the mean of the 64 image tokens, as 30 independent
sigmoids. The bar and bulge questions concern the core; the spiral and edge-on questions concern the disk. The
morphology questions are separate readouts of one image. The fractions of a question always sum to one.

Here 10 learned query tokens, one per question, are put in front of the 64 patch tokens, for a sequence of 74.
They pass through the same 6 blocks, so each question token gathers from the image tokens through attention
what its question needs. After the final layer norm, question token q goes through its own linear map to the
answers of question q, followed by a softmax over those answers. The 10 softmaxes are written back into the
order of the 30 outputs.

Training: soft-label cross-entropy against the vote fractions of the questions that were asked, summed over
questions and averaged over the batch. An unasked question has NaN targets and adds zero. Rung 1 showed a small
gain from the per-question softmax over the sigmoids. The query tokens are the new part.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file with the answer posed as one learned query token per question (10 extra tokens in the sequence), each read out by its own softmax over that question's answers, soft-label cross-entropy"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "soft-label cross-entropy per question against the vote fractions of asked questions, summed over questions, mean over the batch"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly rotated by a multiple of 90 deg and mirrored in training, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "10 learned question tokens prepended to the 64 patch tokens; after the blocks each question token is mapped linearly to its question's answers and a softmax per question gives the fractions; cross-entropy against the vote fractions"
OUTPUT_RULE = "the per-question softmax probabilities (written into the 30-answer order), averaged over the 8 dihedral views of the image, are the 30 vote fractions"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 74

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
SAMPLER_THREADS = 3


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


def build_model(sizes):
    import keras
    from keras import layers, ops

    n_q = len(sizes)
    max_a = max(sizes)
    index = np.concatenate([q * max_a + np.arange(s) for q, s in enumerate(sizes)]).astype("int32")
    invalid = np.zeros((n_q, max_a), np.float32)
    for q, s in enumerate(sizes):
        invalid[q, s:] = -1e9

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    class QuestionTokens(layers.Layer):
        """One learned token per question, put in front of the image tokens."""

        def build(self, shape):
            self.queries = self.add_weight(shape=(1, n_q, shape[-1]), name="queries",
                                           initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            q = ops.zeros_like(tokens[:, :1, :]) + self.queries
            return ops.concatenate([q, tokens], axis=1)

    class QuestionReadout(layers.Layer):
        """Question token q -> linear map -> softmax over the answers of question q; 30 outputs in order."""

        def build(self, shape):
            self.kernel = self.add_weight(shape=(n_q, shape[-1], max_a), name="kernel",
                                          initializer=keras.initializers.RandomNormal(stddev=0.02))
            self.bias = self.add_weight(shape=(n_q, max_a), name="bias", initializer="zeros")

        def call(self, tokens):
            q = tokens[:, :n_q, :]
            logits = ops.einsum("bqd,qda->bqa", q, self.kernel) + self.bias + invalid
            p = ops.softmax(logits, axis=-1)
            flat = ops.reshape(p, (-1, n_q * max_a))
            return ops.take(flat, index, axis=1)

    image = keras.Input((VIEW, VIEW, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)
    x = layers.Reshape((GRID * GRID, WIDTH))(x)
    x = AddPositions(name="positions")(x)
    x = QuestionTokens(name="question_tokens")(x)
    for _ in range(DEPTH):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.MultiHeadAttention(num_heads=HEADS, key_dim=WIDTH // HEADS)(h, h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dense(MLP_UNITS, activation="gelu")(h)
        h = layers.Dense(WIDTH)(h)
        x = layers.Add()([x, h])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    out = QuestionReadout(name="answers")(x)
    return keras.Model(image, out, name="question_token_encoder")


def question_cross_entropy(y_true, y_pred):
    """Soft-label cross-entropy over the answers of asked questions, summed over questions, mean over images."""
    from keras import ops

    mask = ops.isfinite(y_true)
    t = ops.where(mask, y_true, 0.0)
    ce = -ops.sum(t * ops.log(ops.clip(y_pred, 1e-7, 1.0)))
    return ce / ops.cast(ops.shape(y_true)[0], "float32")


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    sizes = [len(a) for a in ctx.questions.values()]
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_model(sizes)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=question_cross_entropy)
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
                fit(augment(x, rng).astype(np.float32), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=8)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    x = augment(np.asarray(cache[rows]), r).astype(np.float32)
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
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.float32)
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
