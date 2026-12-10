"""The best file (candidate 2afd62221ffb: dihedral augmentation, uint8 view cache, 8-view test-time mean) with
ONE change: an auxiliary objective trained jointly with the main loss.

The sequence, the network body, the answer (30 sigmoids, masked MSE), the augmentation, the cache pipeline, the
recipe and the test-time mean are unchanged.

What changes: the labels are 30 noisy numbers per image, which is a thin signal for a network that has to learn
what an image looks like from nothing. Here every batch also carries a masked-patch reconstruction task, as in
SimMIM, jointly with the labels in the same steps rather than as a separate warm-up:
  * In the first half of every batch, 32 of the 64 patch tokens (chosen at random) have their embedding replaced
    by one learned mask token before the positions are added. The other half of the batch is untouched, so the
    label head also sees whole images, as it will at test.
  * A linear head maps every output token to the 768 pixels of its patch. The target is the patch pixels,
    normalised by one global mean and standard deviation measured on the first batch. The error counts only on
    the masked tokens.
  * The loss is the masked MSE on the vote fractions (all images) plus 0.1 x the reconstruction MSE.
At test the mask input is all zeros and only the answers are used. The model has two inputs (image, mask) and
two outputs (answers, reconstruction), and is one keras.Model holding every weight.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "the best file plus joint masked-patch reconstruction: in half of each batch 50% of the tokens become a learned mask token and a linear head rebuilds their pixels (aux weight 0.1)"
CATEGORY = "auxiliary objective"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "masked MSE on the vote fractions of asked questions + 0.1 x MSE of the reconstructed (globally normalised) pixels of the masked patches"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), random dihedral transform in training, cut into an 8x8 grid of 16 px patches, linear embedding, learned positions; in training half of each batch has 32 of 64 tokens replaced by a learned mask token"
FORMULATION_OUTPUT = "30 independent sigmoid outputs read from the mean of the 64 output tokens, masked MSE against the vote fractions; jointly a linear head per output token reconstructs the pixels of masked patches"
OUTPUT_RULE = "with no tokens masked, the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) are the 30 vote fractions; the reconstruction output is unused"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
PATCH_DIM = PATCH * PATCH * 3
N_HIDE = 32
AUX_WEIGHT = 0.1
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


def build_model():
    import keras
    from keras import layers, ops

    class MaskTokens(layers.Layer):
        """Replace the embedding of every token flagged in the mask input by one learned mask token."""

        def build(self, shapes):
            self.token = self.add_weight(shape=(1, 1, shapes[0][-1]), name="mask_token",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            x, hide = inputs
            m = ops.expand_dims(ops.cast(hide, x.dtype), -1)
            return x * (1.0 - m) + m * self.token

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((VIEW, VIEW, 3), name="image")
    hide = keras.Input((N_TOKENS,), name="hide")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)
    x = layers.Reshape((N_TOKENS, WIDTH))(x)
    x = MaskTokens(name="mask_tokens")([x, hide])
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
    pooled = layers.GlobalAveragePooling1D()(x)
    answers = layers.Dense(30, activation="sigmoid", name="answers")(pooled)
    recon = layers.Dense(PATCH_DIM, name="reconstruction")(x)
    return keras.Model([image, hide], [answers, recon], name="masked_patch_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def reconstruction_mse(y_true, y_pred):
    """y_true: (B, 64, 769) = normalised patch pixels + a last channel flagging the masked tokens."""
    from keras import ops

    w = y_true[..., -1]
    err = ops.mean((y_pred - y_true[..., :-1]) ** 2, axis=-1)
    return ops.sum(err * w) / ops.maximum(ops.sum(w), 1.0)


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
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_model()
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=[masked_mse, reconstruction_mse], loss_weights=[1.0, AUX_WEIGHT])
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    norm = {}

    def prepare(x_u8, rows, r):
        x = augment(x_u8, r)
        b = len(x)
        hide = np.zeros((b, N_TOKENS), np.float32)
        n_masked = b // 2
        pick = np.argsort(r.random((n_masked, N_TOKENS)), axis=1)[:, :N_HIDE]
        part = hide[:n_masked]
        np.put_along_axis(part, pick, 1.0, axis=1)
        patches = x.reshape(b, GRID, PATCH, GRID, PATCH, 3).transpose(0, 1, 3, 2, 4, 5).reshape(b, N_TOKENS, PATCH_DIM)
        patches = (patches.astype(np.float32) * (1.0 / 255.0) - norm["mu"]) / norm["sd"]
        recon = np.concatenate([patches, hide[..., None]], axis=-1)
        return [x.astype(np.float32), hide], [targets[rows], recon]

    def fit(inputs, outputs):
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(inputs, outputs, return_dict=True)
        ctx.step(len(inputs[0]), float(logs["loss"]))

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
                if not norm:
                    xf = x.astype(np.float32) / 255.0
                    norm["mu"] = float(xf.mean())
                    norm["sd"] = float(xf.std()) + 1e-6
                fit(*prepare(x, rows, rng))
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and norm and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=8)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    item = prepare(np.asarray(cache[rows]), rows, r)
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
                    inputs, outputs = ready.get(timeout=1.0)
                except queue.Empty:
                    continue
                fit(inputs, outputs)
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

    no_mask = np.zeros((N_VIEWS * PREDICT_BATCH, N_TOKENS), np.float32)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.float32)
        out = model.predict_on_batch([x, no_mask])
        if isinstance(out, dict):
            out = out["answers"]
        elif isinstance(out, (list, tuple)):
            out = out[0]
        out = np.asarray(out, dtype=np.float64).reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
