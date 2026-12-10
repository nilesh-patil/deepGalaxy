"""The best file (candidate 80cf30826068: shifted patch tokenisation, dihedral augmentation, uint8 view cache,
bfloat16 mixed precision, uint8 batches, 8-view test-time mean) with ONE change: how the answer is posed.

The sequence, the tokenisation, the network body, the augmentation, the cache pipeline, the recipe and the
test-time mean are unchanged.

Why: within each question the vote fractions sum to 1, and 30 independent sigmoids do not know that. They
spend capacity learning the constraint and can disagree across the answers of one question. On the float32
pipeline without augmentation, posing the answer as one softmax per question with a soft-label cross-entropy
(candidate cc5d5a2d8865) gained 0.0019 RMSE over the sigmoids (0.1931 -> 0.1912). Since then only the input
side and the recipe have improved, and this target has not been tried on them. The gradient of the
cross-entropy on the logits is simply (prediction - fraction). It stays well conditioned for answers with
small fractions, and the network is short of steps rather than overfitting, so a cleaner gradient per step
should matter.

What changes:
  * the answer layer gives 30 logits in float32; a parameter-free layer applies one softmax to each question's
    group of answers (group sizes taken from ctx.questions), so each question's outputs sum to 1.
  * loss: soft-label cross-entropy -sum_answers fraction * log(prediction) for every asked question, averaged
    over the asked (galaxy, question) pairs of the batch. Unasked questions (NaN targets) add nothing.
  * prediction: the per-question softmax outputs averaged over the 8 dihedral views. An average of
    distributions is still a distribution, so each question's fractions still sum to 1.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file (bf16, shifted patch tokens) with the answer posed as one softmax per question over its answers, trained with soft-label cross-entropy on the asked questions"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "soft-label cross-entropy between each asked question's vote fractions and its softmax, averaged over asked (galaxy, question) pairs"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB, pixel/255), random dihedral transform in training, concatenated with 4 copies shifted 8 px along the diagonals (15 channels), cut into an 8x8 grid of 16 px patches; each flattened 3840-number patch is layer-normalised and linearly embedded, learned positions"
FORMULATION_OUTPUT = "30 logits read from the mean of the 64 output tokens, split into 10 groups with one softmax per question; soft-label cross-entropy against the vote fractions of asked questions"
OUTPUT_RULE = "the per-question softmax outputs averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; each question's fractions sum to 1"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
SHIFT = PATCH // 2
N_COPIES = 5
PATCH_DIM = PATCH * PATCH * 3 * N_COPIES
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


def build_encoder(group_sizes):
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
            return ops.reshape(x, (-1, GRID * GRID, PATCH_DIM))

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    class QuestionSoftmax(layers.Layer):
        """One softmax over each question's consecutive group of answer logits. No weights."""

        def __init__(self, sizes, **kwargs):
            super().__init__(**kwargs)
            self.sizes = [int(s) for s in sizes]

        def call(self, logits):
            parts, lo = [], 0
            for s in self.sizes:
                parts.append(ops.softmax(logits[:, lo:lo + s], axis=-1))
                lo += s
            return ops.concatenate(parts, axis=-1)

        def get_config(self):
            cfg = super().get_config()
            cfg["sizes"] = self.sizes
            return cfg

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patches")(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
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
    logits = layers.Dense(N_ANSWERS, dtype="float32", name="answer_logits")(x)
    out = QuestionSoftmax(group_sizes, dtype="float32", name="answers")(logits)
    return keras.Model(image, out, name="shifted_patch_encoder_question_softmax")


def make_loss(inv_group_size):
    """Soft-label cross-entropy per asked question, averaged over asked (galaxy, question) pairs."""
    inv = np.asarray(inv_group_size, dtype=np.float32)

    def question_cross_entropy(y_true, y_pred):
        from keras import ops

        y_pred = ops.cast(y_pred, "float32")
        y_true = ops.cast(y_true, "float32")
        mask = ops.isfinite(y_true)
        t = ops.where(mask, y_true, 0.0)
        logp = ops.log(ops.maximum(y_pred, 1e-7))
        ce = -ops.sum(ops.where(mask, t * logp, 0.0))
        n_questions = ops.sum(ops.cast(mask, "float32") * inv)
        return ce / ops.maximum(n_questions, 1.0)

    return question_cross_entropy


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
    group_sizes = [len(a) for a in ctx.questions.values()]
    assert sum(group_sizes) == N_ANSWERS
    inv_group_size = np.concatenate([np.full(s, 1.0 / s) for s in group_sizes]).astype(np.float32)

    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_encoder(group_sizes)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=make_loss(inv_group_size))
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
