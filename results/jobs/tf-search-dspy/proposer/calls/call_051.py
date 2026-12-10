"""The best file (2afd62221ffb) with ONE change, the input pipeline: after the first pass, training batches
are drawn, augmented and stepped entirely on the GPU.

Unchanged: the sequence, the network, the answer, the dihedral augmentation, the AdamW recipe and its
time-based schedule, and the 8-view test-time mean. The sequence is the central 256 px at half resolution
(128 px), an 8x8 grid of 16 px patches, a linear embedding and learned positions. The network is 6 pre-norm
blocks of width 192. The answer is 30 sigmoids trained with masked MSE. The recipe is AdamW with weight decay
0.05, a warm-up to 5e-4 over 5% of the time and a cosine to zero, batch 128, float32.

Why: the best run ended with a training loss about equal to its validation MSE. The network is short of
optimiser steps, not overfitting. Each gain so far came from more images per second. In the best file every
step after the first pass still pays for:
  * numpy gathers from the memmap and numpy rot90/flip in 3 Python threads that share the GIL;
  * a float32 batch (25 MB) copied from host to device;
  * one train_on_batch dispatch and a host sync for the loss.

What changes:
  * First pass: as before, the loader processes decode every jpeg once and write the 128 px uint8 view into
    a memmap. The batches that arrive are trained on, now sent to the device as uint8 and cast on the device.
  * Then the whole uint8 cache (about 8.4 GB) is copied into GPU memory in chunks, written in place into one
    donated buffer. The targets go to the GPU too.
  * From then on one jitted call runs a lax.scan of 16 optimiser steps. Each step draws 128 random rows,
    gathers them on the GPU, applies a random dihedral element per image, and does a masked-MSE forward and
    backward pass via model.stateless_call.
  * The AdamW update is written out by hand with the same rule as the Keras one: beta 0.9 / 0.999, eps 1e-7,
    decoupled weight decay times the learning rate, applied to all variables.
  * ctx.step is called once per optimiser step with that step's loss, after each call returns.
  * If the GPU copy fails, training falls back to CPU sampling from the memmap with the same step function.

The trained values are written back into the keras.Model before train() returns. The cache file is deleted.
"""

import multiprocessing
import os
import shutil
import tempfile
from collections import deque

import numpy as np

IDEA = "the best file with the uint8 view cache moved into GPU memory after the first pass; batch sampling, dihedral augmentation and 16 AdamW steps run inside one jitted scan per call (no per-step host transfer)"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255), randomly rotated by a multiple of 90 deg and mirrored in training, cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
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
BETA1 = 0.9
BETA2 = 0.999
EPSILON = 1e-7
WARMUP = 0.05
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
STEPS_PER_CALL = 16
UPLOAD_ROWS = 8192
COMPILE_RESERVE = 40.0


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


# --- loader processes (first pass only): decode, store into the shared cache file, return the views ---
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

    image = keras.Input((VIEW, VIEW, 3), name="image")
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
    out = layers.Dense(n_outputs, activation=output_activation, name="answers")(x)
    return keras.Model(image, out, name="patch_encoder")


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras
    import jax
    import jax.numpy as jnp
    from jax import lax

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss="mse")
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    def done_share():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    # --- the training state and one hand-written AdamW step (the Keras AdamW update rule) ---
    tv0 = [jnp.array(v.value) for v in model.trainable_variables]
    ntv0 = [jnp.array(v.value) for v in model.non_trainable_variables]
    state = (tv0, ntv0, [jnp.zeros_like(p) for p in tv0], [jnp.zeros_like(p) for p in tv0],
             jnp.zeros((), jnp.float32))

    def loss_fn(tv, ntv, x, y):
        pred, ntv_new = model.stateless_call(tv, ntv, x.astype(jnp.float32), training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv_new

    def update(st, x, y, lr):
        tv, ntv, m, v, t = st
        (loss, ntv), grads = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, x, y)
        t = t + 1.0
        alpha = lr * jnp.sqrt(1.0 - BETA2 ** t) / (1.0 - BETA1 ** t)
        new_tv, new_m, new_v = [], [], []
        for p, g, mi, vi in zip(tv, grads, m, v):
            p = p - p * (WEIGHT_DECAY * lr)
            mi = mi + (g - mi) * (1.0 - BETA1)
            vi = vi + (g * g - vi) * (1.0 - BETA2)
            p = p - mi * alpha / (jnp.sqrt(vi) + EPSILON)
            new_tv.append(p)
            new_m.append(mi)
            new_v.append(vi)
        return (new_tv, ntv, new_m, new_v, t), loss

    host_step = jax.jit(lambda st, x, y, lr: update(st, x, y, lr), donate_argnums=(0,))

    def gpu_dihedral(x, ks):
        views = []
        for k in range(N_VIEWS):
            v = jnp.rot90(x, k % 4, axes=(1, 2))
            if k >= 4:
                v = jnp.flip(v, axis=2)
            views.append(v)
        stacked = jnp.stack(views)   # (8, B, H, W, C) uint8
        return stacked[ks, jnp.arange(x.shape[0])]

    def run(st, key, lrs, cache_dev, targets_dev):
        def body(carry, lr):
            s, k = carry
            k, k_rows, k_views = jax.random.split(k, 3)
            rows = jax.random.randint(k_rows, (BATCH,), 0, n)
            ks = jax.random.randint(k_views, (BATCH,), 0, N_VIEWS)
            x = gpu_dihedral(jnp.take(cache_dev, rows, axis=0), ks)
            y = jnp.take(targets_dev, rows, axis=0)
            s, loss = update(s, x, y, lr)
            return (s, k), loss

        (st, key), losses = lax.scan(body, (st, key), lrs)
        return st, key, losses

    run_jit = jax.jit(run, donate_argnums=(0, 1))

    def put_chunk(big, chunk, lo):
        z = jnp.zeros((), jnp.int32)
        return lax.dynamic_update_slice(big, chunk, (lo, z, z, z))

    put_jit = jax.jit(put_chunk, donate_argnums=(0,))

    def fit_host(x, y):
        nonlocal state
        state, loss = host_step(state, x, y, np.float32(rate(done_share())))
        ctx.step(len(x), float(loss))

    cache_dev = None
    try:
        # --- first pass: decode every image once, fill the cache, train on what arrives ---
        rng = np.random.default_rng(0)
        order = rng.permutation(n)
        chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
        pending, nxt = deque(), 0
        while ctx.time_left() > stop_before and (pending or nxt < len(chunks)):
            while len(pending) < 24 and nxt < len(chunks):
                pending.append(pool.apply_async(_load_and_store, (chunks[nxt],)))
                nxt += 1
            rows, x = pending.popleft().get()
            if len(rows) == BATCH:   # the short remainder is only cached, so one input shape is compiled
                fit_host(augment(x, rng), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            on_gpu = False
            if ctx.time_left() > stop_before + COMPILE_RESERVE:
                try:
                    step_rows = min(UPLOAD_ROWS, n)
                    starts = list(range(0, n - step_rows, step_rows)) + [n - step_rows]
                    big = jnp.zeros((n, VIEW, VIEW, 3), jnp.uint8)
                    for lo in starts:
                        chunk = np.ascontiguousarray(cache[lo:lo + step_rows])
                        big = put_jit(big, chunk, np.int32(lo))
                    big.block_until_ready()
                    cache_dev = big
                    on_gpu = True
                except Exception:
                    cache_dev = None
                    on_gpu = False

            if on_gpu:
                # --- GPU phase: sampling, augmentation and 16 optimiser steps per jitted call ---
                targets_dev = jnp.asarray(targets)
                key = jax.random.PRNGKey(1)
                while ctx.time_left() > stop_before:
                    lrs = np.full((STEPS_PER_CALL,), rate(done_share()), np.float32)
                    state, key, losses = run_jit(state, key, lrs, cache_dev, targets_dev)
                    for loss in np.asarray(losses):
                        ctx.step(BATCH, float(loss))
            else:
                # --- fallback: random batches from the memmap, prepared on the CPU ---
                r = np.random.default_rng(1)
                while ctx.time_left() > stop_before:
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    fit_host(augment(np.asarray(cache[rows]), r), targets[rows])
    finally:
        pool.terminate()
        if cache_dev is not None:
            try:
                cache_dev.delete()
            except Exception:
                pass
            cache_dev = None
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    # --- the trained values back into the keras.Model ---
    tv, ntv = state[0], state[1]
    for var, val in zip(model.trainable_variables, tv):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, ntv):
        var.assign(val)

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
