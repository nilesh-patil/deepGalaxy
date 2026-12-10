"""The best file (candidate 672b10e2a09a: shifted patch tokens, dihedral augmentation, uint8 view cache moved to
the GPU, jitted GPU sampling, hand-written AdamW, bf16, 8-view test-time mean) with ONE change to how a galaxy
becomes a sequence during training: token dropping.

Why: the results show a network that is short of optimiser steps, not one that overfits. The training loss ends
near the validation MSE, and batch 256 (more images, half the steps) lost to batch 128. On the GPU cache
pipeline the speed (about 7.5k images/s in steady state) matched the CPU-sampler pipeline. Doubling the batch
nearly doubled the time per step. Together these say the GPU step itself sets the pace. About 85% of its work
is the 6 transformer blocks on 64 tokens. Drop half the tokens and each step costs roughly half, so many more
steps fit in the same budget at the same batch size. Masking half the image tokens to speed up training is the
idea of arXiv:2212.00794 (and the cheap encoder of arXiv:2111.06377). Applied here, it keeps the galaxy itself:
the images are centred and scaled to the galaxy, so the central 4x4 tokens (the central 128 px of the original
image) are always kept. Only the outskirts are subsampled: 16 of the 48 outer tokens, chosen at random per image
and per step. That is also a mild augmentation. The dihedral transform leaves the central 4x4 block in place.

What changes:
  * the model has a second input, the ids of the tokens to keep. A weightless layer selects those patch vectors
    (a one-hot batched matmul, exact) before the patch layer norm and the linear patch projection. The learned
    position table is looked up at the same ids, so a kept token carries its true position.
  * for the first 80% of the budget the training sequence is 32 tokens (16 central + 16 random outer). For the
    last 20% (low learning rate, end of the cosine) it is all 64 tokens, so the network adapts to the full
    sequence it sees at test (unmasked tuning as in arXiv:2212.00794). That is a second compilation of the step.
  * predict feeds all 64 tokens, as before. Everything else is unchanged: network, answer, loss, augmentation,
    schedule, test-time mean.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque
from functools import partial

import numpy as np

IDEA = "the best file with token dropping in training: for the first 80% of the budget each image keeps its 16 central tokens and 16 random of its 48 outer tokens (32 of 64), so steps cost about half; all 64 tokens in the last 20% and at test"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB), random dihedral transform in training, plus 4 copies shifted 8 px diagonally (15 channels), 8x8 grid of 16 px patches, layer norm + linear embedding, learned positions; first 80% of training keeps 32 tokens: central 4x4 + 16 random outer"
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
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
BETA_1 = 0.9
BETA_2 = 0.999
ADAM_EPS = 1e-7
WARMUP = 0.05
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 5
FULL_FROM = 0.8
CENTRE_IDS = [r * GRID + c for r in range(2, 6) for c in range(2, 6)]
OUTER_IDS = [i for i in range(N_TOKENS) if i not in CENTRE_IDS]
N_OUTER_KEEP = 16
N_KEEP = len(CENTRE_IDS) + N_OUTER_KEEP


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


def all_ids_np(b):
    return np.ascontiguousarray(np.broadcast_to(np.arange(N_TOKENS, dtype=np.int32), (b, N_TOKENS)))


def keep_ids_np(b, rng):
    """(b, 32) int32: the 16 central token ids and 16 random outer ids per row."""
    pick = np.argsort(rng.random((b, len(OUTER_IDS))), axis=1)[:, :N_OUTER_KEEP]
    outer = np.asarray(OUTER_IDS, dtype=np.int32)[pick]
    centre = np.broadcast_to(np.asarray(CENTRE_IDS, dtype=np.int32), (b, len(CENTRE_IDS)))
    return np.ascontiguousarray(np.concatenate([centre, outer], axis=1).astype(np.int32))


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
            return ops.reshape(x, (-1, GRID * GRID, PATCH_DIM))

        def compute_output_shape(self, input_shape):
            return (input_shape[0], GRID * GRID, PATCH_DIM)

    class SelectTokens(layers.Layer):
        """Keeps the patch vectors at the given token ids (one-hot batched matmul, exact). No weights."""

        def call(self, inputs):
            patches, ids = inputs
            onehot = ops.one_hot(ops.cast(ids, "int32"), N_TOKENS, dtype=patches.dtype)
            return ops.einsum("bkn,bnd->bkd", onehot, patches)

        def compute_output_shape(self, input_shape):
            p_shape, i_shape = input_shape
            return (p_shape[0], i_shape[1], p_shape[2])

    class AddPositions(layers.Layer):
        """One learned vector per grid position, looked up at the kept token ids and added to the tokens."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_TOKENS, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, ids = inputs
            onehot = ops.one_hot(ops.cast(ids, "int32"), N_TOKENS, dtype=tokens.dtype)
            pos = ops.einsum("bkn,nd->bkd", onehot, ops.cast(self.table, tokens.dtype))
            return tokens + pos

        def compute_output_shape(self, input_shape):
            return input_shape[0]

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patches")(x)
    x = SelectTokens(name="keep_tokens")([x, keep])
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
    return keras.Model([image, keep], out, name="shifted_patch_encoder_token_drop")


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
    import jax
    import jax.numpy as jnp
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
    dev = jax.devices()[0]

    def progress():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    state = {
        "tv": [jax.device_put(np.asarray(v.value, dtype=np.float32), dev) for v in model.trainable_variables],
        "ntv": [jax.device_put(np.asarray(v.value), dev) for v in model.non_trainable_variables],
    }
    state["mom"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["sec"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["count"] = jax.device_put(np.zeros((), np.float32), dev)

    def loss_fn(tv, ntv, x, ids, y):
        pred, ntv_new = model.stateless_call(tv, ntv, [x, ids], training=True)
        pred = jnp.asarray(pred, jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv_new

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    @partial(jax.jit, donate_argnums=(0, 2, 3))
    def train_step(tv, ntv, mom, sec, count, lr, x, ids, y):
        (loss, ntv_new), grads = grad_fn(tv, ntv, x, ids, y)
        count = count + 1.0
        c1 = 1.0 - BETA_1 ** count
        c2 = 1.0 - BETA_2 ** count
        new_tv, new_mom, new_sec = [], [], []
        for w, g, m, s in zip(tv, grads, mom, sec):
            g = g.astype(jnp.float32)
            m = BETA_1 * m + (1.0 - BETA_1) * g
            s = BETA_2 * s + (1.0 - BETA_2) * g * g
            w = w - lr * WEIGHT_DECAY * w
            w = w - lr * (m / c1) / (jnp.sqrt(s / c2) + ADAM_EPS)
            new_tv.append(w)
            new_mom.append(m)
            new_sec.append(s)
        return new_tv, ntv_new, new_mom, new_sec, count, loss

    def dihedral_on_gpu(x, ks):
        variants = []
        for k in range(N_VIEWS):
            v = jnp.rot90(x, k % 4, axes=(1, 2))
            if k >= 4:
                v = jnp.flip(v, axis=2)
            variants.append(v)
        stacked = jnp.stack(variants)
        return stacked[ks, jnp.arange(x.shape[0])]

    centre_ids_dev = jnp.asarray(CENTRE_IDS, dtype=jnp.int32)
    outer_ids_dev = jnp.asarray(OUTER_IDS, dtype=jnp.int32)

    @partial(jax.jit, static_argnums=(3,))
    def sample(cache_dev, targets_dev, key, full):
        key, k_rows, k_aug, k_keep = jax.random.split(key, 4)
        rows = jax.random.randint(k_rows, (BATCH,), 0, n)
        x = jnp.take(cache_dev, rows, axis=0)
        ks = jax.random.randint(k_aug, (BATCH,), 0, N_VIEWS)
        if full:
            ids = jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32), (BATCH, N_TOKENS))
        else:
            noise = jax.random.uniform(k_keep, (BATCH, len(OUTER_IDS)))
            pick = jnp.argsort(noise, axis=1)[:, :N_OUTER_KEEP]
            outer = outer_ids_dev[pick]
            centre = jnp.broadcast_to(centre_ids_dev, (BATCH, len(CENTRE_IDS)))
            ids = jnp.concatenate([centre, outer], axis=1).astype(jnp.int32)
        return dihedral_on_gpu(x, ks), jnp.take(targets_dev, rows, axis=0), ids, key

    pending_loss = [None]

    def fit(x, y, ids):
        lr = np.float32(rate(progress()))
        s = state
        s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], loss = train_step(
            s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], lr, x, ids, y)
        if pending_loss[0] is not None:
            ctx.step(BATCH, float(pending_loss[0]))
        pending_loss[0] = loss

    def host_ids(r):
        if progress() >= FULL_FROM:
            return all_ids_np(BATCH)
        return keep_ids_np(BATCH, r)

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
                ids = host_ids(rng)
                fit(jax.device_put(augment(x, rng), dev), jax.device_put(targets[rows], dev),
                    jax.device_put(ids, dev))
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            on_gpu = False
            cache_dev = targets_dev = None
            key = None
            try:
                cache_dev = jax.device_put(np.asarray(cache), dev)
                targets_dev = jax.device_put(targets, dev)
                key = jax.device_put(jax.random.PRNGKey(1), dev)
                x0, _, _, key = sample(cache_dev, targets_dev, key, progress() >= FULL_FROM)
                x0.block_until_ready()
                on_gpu = True
            except Exception:
                cache_dev = targets_dev = None

            if on_gpu:
                while ctx.time_left() > stop_before:
                    full = progress() >= FULL_FROM
                    x, y, ids, key = sample(cache_dev, targets_dev, key, full)
                    fit(x, y, ids)
                cache_dev = targets_dev = None
            else:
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
                    ids = host_ids(rng)
                    fit(jax.device_put(x, dev), jax.device_put(y, dev), jax.device_put(ids, dev))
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

    if pending_loss[0] is not None:
        ctx.step(BATCH, float(pending_loss[0]))
        pending_loss[0] = None
    for var, val in zip(model.trainable_variables, state["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, state["ntv"]):
        var.assign(val)

    pred_ids = all_ids_np(N_VIEWS * PREDICT_BATCH)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch([x, pred_ids]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
