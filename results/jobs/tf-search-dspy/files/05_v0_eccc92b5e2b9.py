"""Token-dropping GPU-cache pipeline (rebuilt from its description, its source was not shown) with ONE change:
the learning-rate schedule.

Why: the schedule of the base is written in fractions of the whole clock, but the first optimiser step
only finishes after imports, loader start-up and JIT compilation (about 40 s). In a 300 s run that is
more than the 5% warm-up, so training starts at the peak rate with no warm-up, and the earliest part of
the cosine is spent on nothing. Here the schedule is counted from the moment of the first optimiser step:
a linear warm-up over 5% of the remaining time, then a cosine to zero at the end of the budget. Since the
network is short of optimiser steps (training loss ends near validation MSE) and the warm-up now protects
the start, the peak is raised from 5e-4 to 1e-3.

Pipeline otherwise as described for the current best file:
* First pass: 7 spawn loader processes decode every image once (central 128 px of img.reduce(2)) into a
  uint8 host cache; every full batch of 128 is trained on as it arrives (dihedral augmentation on the GPU).
* Then the cache (about 8.4 GB) and the targets go to the GPU; a jitted sampler draws random rows and applies
  a random dihedral element per image with a precomputed (8, H*W) pixel permutation. CPU sampler threads are
  the fallback if the GPU copy fails.
* Model: uint8 image -> Rescaling(1/255) -> weightless shifted patch tokens (view plus 4 copies shifted
  8 px diagonally, zero padded, 15 channels, 8x8 grid of 16 px patches), arXiv:2112.13492 -> token
  selection -> LayerNorm -> Dense(192) patch projection -> learned positions at the kept ids -> 6 pre-norm
  blocks (3 heads, MLP 768) -> LayerNorm -> mean over tokens -> Dense(30, sigmoid, float32). mixed_bfloat16.
* Token dropping: first 80% of the clock the 16 central tokens plus 16 random outer ones; then all 64.
* Hand-written AdamW (decoupled weight decay 0.05), batch 128, masked MSE. Test: 8 dihedral views, mean.
"""

import multiprocessing
import queue
import threading
from functools import partial

import numpy as np

IDEA = "token-dropping GPU-cache base (rebuilt) with the learning-rate schedule counted from the first optimiser step (5% warm-up, cosine to zero) and the peak raised from 5e-4 to 1e-3"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB uint8) plus 4 diagonal 8 px shifted copies, 8x8 grid of 16 px patches; 16 central + 16 random outer tokens for the first 80% of the time, all 64 after and at test; learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs read from the mean of the output tokens; masked MSE against the vote fractions of asked questions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views are the vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
SHIFT = 8
CHANNELS = 15
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 1e-3
WEIGHT_DECAY = 0.05
WARMUP = 0.05          # share of the time after the first optimiser step spent on the linear warm-up
FULL_FROM = 0.8
KEEP_OUTER = 16
N_VIEWS = 8
PREDICT_BATCH = 64
WORKERS = 7
CPU_SAMPLERS = 5

CENTRAL = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER = np.array([i for i in range(N_TOKENS) if i not in set(CENTRAL.tolist())], np.int32)


def view(img):
    """Central 256 px of the image at half resolution, (128, 128, 3) uint8."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return np.ascontiguousarray(half[lo:lo + VIEW, lo:lo + VIEW, :3])


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_rows(rows):
    return rows, np.stack([view(_SPLIT.image(int(i))) for i in rows])


def dihedral_perms():
    """(8, H*W) pixel permutations: out_flat = in_flat[perm] is a rotation / flip of the view."""
    idx = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW)
    out = []
    for flip in (False, True):
        base = idx[:, ::-1] if flip else idx
        for k in range(4):
            out.append(np.ascontiguousarray(np.rot90(base, k)).reshape(-1))
    return np.stack(out).astype(np.int32)


def rate(progress, start):
    """Learning rate at clock share ``progress``, the schedule counted from clock share ``start`` (first step)."""
    span = max(1e-6, 1.0 - start)
    p = min(1.0, max(0.0, (progress - start) / span))
    if p < WARMUP:
        return PEAK_LR * max(p, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * (p - WARMUP) / (1.0 - WARMUP)))


def build_model(n_outputs, activation):
    import keras
    from keras import layers, ops

    class ShiftedPatches(layers.Layer):
        """The view and 4 diagonally shifted copies (zero padded), cut into 64 flattened 16 px patches."""

        def build(self, input_shape):
            pass

        def call(self, x):
            padded = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            copies = [x]
            for dy, dx in ((0, 0), (0, 2 * SHIFT), (2 * SHIFT, 0), (2 * SHIFT, 2 * SHIFT)):
                copies.append(padded[:, dy:dy + VIEW, dx:dx + VIEW, :])
            z = ops.concatenate(copies, axis=-1)
            z = ops.reshape(z, (-1, GRID, PATCH, GRID, PATCH, CHANNELS))
            z = ops.transpose(z, (0, 1, 3, 2, 4, 5))
            return ops.reshape(z, (-1, N_TOKENS, PATCH * PATCH * CHANNELS))

        def compute_output_shape(self, input_shape):
            return (input_shape[0], N_TOKENS, PATCH * PATCH * CHANNELS)

    class SelectTokens(layers.Layer):
        """Keeps the tokens whose ids are given (one-hot selection, no weights)."""

        def build(self, tokens_shape, keep_shape):
            pass

        def call(self, tokens, keep):
            pick = ops.cast(ops.one_hot(keep, N_TOKENS), tokens.dtype)
            return ops.einsum("bkn,bnd->bkd", pick, tokens)

        def compute_output_shape(self, tokens_shape, keep_shape):
            return (tokens_shape[0], keep_shape[1], tokens_shape[2])

    class AddPositions(layers.Layer):
        """A learned (64, width) table looked up at the kept token ids."""

        def build(self, tokens_shape, keep_shape):
            self.table = self.add_weight(shape=(N_TOKENS, tokens_shape[-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens, keep):
            pick = ops.cast(ops.one_hot(keep, N_TOKENS), tokens.dtype)
            return tokens + ops.einsum("bkn,nd->bkd", pick, ops.cast(self.table, tokens.dtype))

        def compute_output_shape(self, tokens_shape, keep_shape):
            return tokens_shape

    class MeanTokens(layers.Layer):
        def build(self, input_shape):
            pass

        def call(self, x):
            return ops.mean(x, axis=1)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[2])

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patch_tokens")(x)
    x = SelectTokens(name="select_tokens")(x, keep)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
    x = AddPositions(name="positions")(x, keep)
    for _ in range(DEPTH):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.MultiHeadAttention(num_heads=HEADS, key_dim=WIDTH // HEADS)(h, h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dense(MLP_UNITS, activation="gelu")(h)
        h = layers.Dense(WIDTH)(h)
        x = layers.Add()([x, h])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = MeanTokens(name="mean_tokens")(x)
    out = layers.Dense(n_outputs, activation=activation, dtype="float32", name="answers")(x)
    return keras.Model([image, keep], out, name="patch_encoder")


def train(ctx):
    split = ctx.train_split()
    n_rows = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    order = np.random.default_rng(0).permutation(n_rows)
    chunks = [order[lo:lo + BATCH] for lo in range(0, n_rows, BATCH)]
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    arriving = pool.imap_unordered(_load_rows, chunks)

    import jax
    import jax.numpy as jnp
    import keras

    keras.config.set_dtype_policy("mixed_bfloat16")
    keras.utils.set_random_seed(0)
    means = np.asarray(ctx.answer_means, dtype=np.float64)

    def done():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    model = build_model(30, "sigmoid")

    def loss_fn(tv, ntv, x, keep, y):
        out, ntv = model.stateless_call(tv, ntv, [x, keep], training=True)
        pred = out.astype(jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        return jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0), ntv

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def train_step(tv, m, v, ntv, x, keep, y, lr, t):
        (loss, ntv), g = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, x, keep, y)
        c1 = 1.0 - 0.9 ** t
        c2 = 1.0 - 0.999 ** t
        m = [0.9 * a + 0.1 * b for a, b in zip(m, g)]
        v = [0.999 * a + 0.001 * b * b for a, b in zip(v, g)]
        tv = [w - lr * ((a / c1) / (jnp.sqrt(b / c2) + 1e-7) + WEIGHT_DECAY * w) for w, a, b in zip(tv, m, v)]
        return tv, m, v, ntv, loss

    perms_dev = jnp.asarray(dihedral_perms())

    def augment(key, flat):
        d = jax.random.randint(key, (flat.shape[0],), 0, N_VIEWS)
        flat = jax.vmap(lambda img, p: jnp.take(img, p, axis=0))(flat, perms_dev[d])
        return flat.reshape(flat.shape[0], VIEW, VIEW, 3)

    @jax.jit
    def from_host(i, x):
        key = jax.random.fold_in(jax.random.key(1), i)
        return augment(key, x.reshape(x.shape[0], VIEW * VIEW, 3))

    @jax.jit
    def sample(i, cache, labels):
        k1, k2 = jax.random.split(jax.random.fold_in(jax.random.key(2), i))
        rows = jax.random.randint(k1, (BATCH,), 0, cache.shape[0])
        return augment(k2, jnp.take(cache, rows, axis=0)), jnp.take(labels, rows, axis=0)

    @jax.jit
    def drop_keep(i):
        key = jax.random.fold_in(jax.random.key(3), i)
        noise = jax.random.uniform(key, (BATCH, OUTER.size))
        pick = jnp.argsort(noise, axis=1)[:, :KEEP_OUTER]
        outer = jnp.asarray(OUTER)[pick]
        central = jnp.broadcast_to(jnp.asarray(CENTRAL)[None, :], (BATCH, CENTRAL.size))
        return jnp.concatenate([central, outer], axis=1).astype(jnp.int32)

    @jax.jit
    def infer(tv, ntv, x):
        b = x.shape[0]
        flat = x.reshape(b, VIEW * VIEW, 3)
        views = jnp.take(flat, perms_dev, axis=1)
        views = jnp.swapaxes(views, 0, 1).reshape(N_VIEWS * b, VIEW, VIEW, 3)
        keep = jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32)[None, :], (N_VIEWS * b, N_TOKENS))
        out, _ = model.stateless_call(tv, ntv, [views, keep], training=False)
        return jnp.mean(out.astype(jnp.float32).reshape(N_VIEWS, b, -1), axis=0)

    keep_full = jnp.asarray(np.tile(np.arange(N_TOKENS, dtype=np.int32)[None, :], (BATCH, 1)))
    tv = [jnp.array(w.value) for w in model.trainable_variables]
    ntv = [jnp.array(w.value) for w in model.non_trainable_variables]
    box = {"tv": tv, "m": [jnp.zeros_like(w) for w in tv], "v": [jnp.zeros_like(w) for w in tv],
           "ntv": ntv, "t": 0, "pending": None, "full": False, "start": None}

    def optimise(x, y):
        progress = done()
        if box["start"] is None:
            box["start"] = progress
        if progress >= FULL_FROM and not box["full"]:
            box["full"] = True
            warm = np.zeros((PREDICT_BATCH, VIEW, VIEW, 3), np.uint8)
            jax.block_until_ready(infer(box["tv"], box["ntv"], warm))
        keep = keep_full if box["full"] else drop_keep(np.uint32(box["t"]))
        box["t"] += 1
        out = train_step(box["tv"], box["m"], box["v"], box["ntv"], x, keep, y,
                         np.float32(rate(progress, box["start"])), np.float32(box["t"]))
        box["tv"], box["m"], box["v"], box["ntv"], loss = out
        if box["pending"] is not None:
            ctx.step(BATCH, float(box["pending"]))
        box["pending"] = loss

    # first pass: decode once, cache, and train on every full batch as it arrives
    cache = np.empty((n_rows, VIEW * VIEW, 3), np.uint8)
    stopped = False
    for rows, views in arriving:
        cache[rows] = views.reshape(len(rows), VIEW * VIEW, 3)
        if len(rows) == BATCH:
            optimise(from_host(np.uint32(box["t"]), views), jnp.asarray(targets[rows]))
        if ctx.time_left() <= stop_before:
            stopped = True
            break
    pool.terminate()

    if not stopped and ctx.time_left() > stop_before + 20:
        on_gpu = False
        try:
            cache_dev = jax.device_put(cache)
            labels_dev = jax.device_put(targets)
            jax.block_until_ready(cache_dev)
            on_gpu = True
        except Exception:
            on_gpu = False
        if on_gpu:
            cache = None
            i = 0
            while ctx.time_left() > stop_before:
                x, y = sample(np.uint32(i), cache_dev, labels_dev)
                i += 1
                optimise(x, y)
        else:
            feed = queue.Queue(maxsize=16)
            halt = threading.Event()

            def producer(seed):
                rng = np.random.default_rng(seed)
                while not halt.is_set():
                    rows = np.sort(rng.integers(0, n_rows, BATCH))
                    item = (cache[rows], targets[rows])
                    while not halt.is_set():
                        try:
                            feed.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            pass

            threads = [threading.Thread(target=producer, args=(s + 10,), daemon=True) for s in range(CPU_SAMPLERS)]
            for th in threads:
                th.start()
            while ctx.time_left() > stop_before:
                try:
                    flat, y = feed.get(timeout=1.0)
                except queue.Empty:
                    continue
                optimise(from_host(np.uint32(box["t"]), flat.reshape(BATCH, VIEW, VIEW, 3)), jnp.asarray(y))
            halt.set()

    if box["pending"] is not None:
        ctx.step(BATCH, float(box["pending"]))
        box["pending"] = None
    for var, val in zip(model.trainable_variables, box["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, box["ntv"]):
        var.assign(val)
    final_tv, final_ntv = box["tv"], box["ntv"]

    def predict(images):
        outs = []
        for lo in range(0, len(images), PREDICT_BATCH):
            part = images[lo:lo + PREDICT_BATCH]
            x = np.stack([view(im) for im in part])
            k = len(x)
            if k < PREDICT_BATCH:
                x = np.concatenate([x, np.zeros((PREDICT_BATCH - k,) + x.shape[1:], np.uint8)])
            outs.append(np.asarray(infer(final_tv, final_ntv, x), dtype=np.float64)[:k])
        out = np.concatenate(outs)
        out = np.where(np.isfinite(out), out, means[None, :])
        return np.clip(out, 0.0, 1.0)

    return {"predict": predict, "model": model}
