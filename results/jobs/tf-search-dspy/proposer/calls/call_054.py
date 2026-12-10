"""The best file (candidate 672b10e2a09a: shifted patch tokens, dihedral augmentation, bf16, uint8 batches, GPU
view cache with jitted sampling, hand-written AdamW, 8-view test-time mean) with ONE change to the recipe: the
GPU cache is filled during the first pass, and the GPU trains on it while it waits for the decoders.

The sequence, the network, the answer (30 sigmoids, masked MSE), the augmentation, the schedule and the test-time
mean are unchanged.

Why: in the best file the first pass over the jpegs (7 spawn workers, about 2.8k images/s, about 61 s for the
172k images) sets the training speed. The jitted GPU step can run far faster than that, so during the first pass
the GPU mostly waits. At the end of the pass the whole 8.4 GB memmap is also copied to the GPU in one go, which
stalls training for several seconds. In a 300 s budget the first pass is about a third of the run, so the time
lost there decides much of the result. Images seen in the budget has been the strongest lever in every
measurement so far.

What changes:
  * at the start an empty (N, 128, 128, 3) uint8 array is made on the GPU, with the targets and the order of
    the first pass.
  * each decoded batch is written into it by a jitted scatter that donates the cache buffer, so the update is
    done in place. The batch is then gathered back and augmented on the GPU and trained on, as in the
    second phase.
  * while the next decoded batch is not ready, the loop takes extra steps on random galaxies already in the
    GPU cache (uniform over the loaded prefix of the pass order, random dihedral element). There are at most
    4 such steps per decoded batch, and they start only once 16 batches are loaded. No CPU work per image is
    added.
  * after the pass nothing is copied: sampling simply runs over all N rows.
The workers still write the memmap. If the GPU cache cannot be made, the file falls back to the best file's
behaviour (CPU augmentation in the first pass, then a bulk copy or CPU sampler threads).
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

IDEA = "the best file with the GPU view cache filled batch by batch during the first jpeg pass, plus extra GPU-sampled steps on already-loaded galaxies whenever the next decoded batch is not ready, so the GPU never waits for the decoders"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB, pixel/255), random dihedral transform in training, concatenated with 4 copies shifted 8 px along the diagonals (15 channels), cut into an 8x8 grid of 16 px patches; each flattened 3840-number patch is layer-normalised and linearly embedded, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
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
BETA_1 = 0.9
BETA_2 = 0.999
ADAM_EPS = 1e-7
WARMUP = 0.05
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 5
MAX_REPLAY = 4
MIN_REPLAY_ROWS = 16 * BATCH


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
            return ops.reshape(x, (-1, GRID * GRID, PATCH_DIM))

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + ops.cast(self.table, tokens.dtype)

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
    out = layers.Dense(n_outputs, activation=output_activation, dtype="float32", name="answers")(x)
    return keras.Model(image, out, name="shifted_patch_encoder")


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

    state = {
        "tv": [jax.device_put(np.asarray(v.value, dtype=np.float32), dev) for v in model.trainable_variables],
        "ntv": [jax.device_put(np.asarray(v.value), dev) for v in model.non_trainable_variables],
    }
    state["mom"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["sec"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["count"] = jax.device_put(np.zeros((), np.float32), dev)

    def loss_fn(tv, ntv, x, y):
        pred, ntv_new = model.stateless_call(tv, ntv, x, training=True)
        pred = jnp.asarray(pred, jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv_new

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    @partial(jax.jit, donate_argnums=(0, 2, 3))
    def train_step(tv, ntv, mom, sec, count, lr, x, y):
        (loss, ntv_new), grads = grad_fn(tv, ntv, x, y)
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

    def _fetch(cache_dev, targets_dev, rows, key):
        key, k_aug = jax.random.split(key)
        x = jnp.take(cache_dev, rows, axis=0)
        ks = jax.random.randint(k_aug, (BATCH,), 0, N_VIEWS)
        return dihedral_on_gpu(x, ks), jnp.take(targets_dev, rows, axis=0), key

    fetch = jax.jit(_fetch)

    @jax.jit
    def sample_prefix(cache_dev, targets_dev, order_dev, count, key):
        key, k_rows = jax.random.split(key)
        idx = jax.random.randint(k_rows, (BATCH,), 0, count)
        rows = jnp.take(order_dev, idx)
        return _fetch(cache_dev, targets_dev, rows, key)

    @jax.jit
    def sample(cache_dev, targets_dev, key):
        key, k_rows = jax.random.split(key)
        rows = jax.random.randint(k_rows, (BATCH,), 0, n)
        return _fetch(cache_dev, targets_dev, rows, key)

    @partial(jax.jit, donate_argnums=(0,))
    def insert(cache_dev, rows, x):
        return cache_dev.at[rows].set(x)

    pending_loss = [None]

    def fit(x, y):
        lr = np.float32(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        s = state
        s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], loss = train_step(
            s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], lr, x, y)
        if pending_loss[0] is not None:
            ctx.step(BATCH, float(pending_loss[0]))
        pending_loss[0] = loss

    rng = np.random.default_rng(0)
    order = rng.permutation(n)

    gpu = {"cache": None, "targets": None, "order": None, "key": None}
    on_gpu = False
    try:
        gpu["cache"] = jnp.zeros((n, VIEW, VIEW, 3), dtype=jnp.uint8)
        gpu["cache"].block_until_ready()
        gpu["targets"] = jax.device_put(targets, dev)
        gpu["order"] = jax.device_put(order.astype(np.int32), dev)
        gpu["key"] = jax.device_put(jax.random.PRNGKey(1), dev)
        on_gpu = True
    except Exception:
        gpu = {"cache": None, "targets": None, "order": None, "key": None}
        on_gpu = False

    stop = threading.Event()
    threads = []
    try:
        chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
        pending, nxt = deque(), 0
        loaded = 0
        first_insert = True
        while ctx.time_left() > stop_before and (pending or nxt < len(chunks)):
            while len(pending) < 24 and nxt < len(chunks):
                pending.append(pool.apply_async(_load_and_store, (chunks[nxt],)))
                nxt += 1
            if on_gpu and loaded >= MIN_REPLAY_ROWS:
                replays = 0
                while (replays < MAX_REPLAY and not pending[0].ready()
                       and ctx.time_left() > stop_before):
                    x, y, gpu["key"] = sample_prefix(gpu["cache"], gpu["targets"], gpu["order"],
                                                     np.int32(loaded), gpu["key"])
                    fit(x, y)
                    replays += 1
            rows, x = pending.popleft().get()
            m = len(rows)
            if on_gpu:
                r = np.asarray(rows, dtype=np.int32)
                if m < BATCH:
                    pad = BATCH - m
                    r = np.concatenate([r, np.repeat(r[:1], pad)])
                    x = np.concatenate([x, np.repeat(x[:1], pad, axis=0)], axis=0)
                r_dev = jax.device_put(r, dev)
                x_dev = jax.device_put(np.ascontiguousarray(x), dev)
                try:
                    gpu["cache"] = insert(gpu["cache"], r_dev, x_dev)
                    if first_insert:
                        gpu["cache"].block_until_ready()
                        first_insert = False
                except Exception:
                    if not first_insert:
                        raise
                    gpu = {"cache": None, "targets": None, "order": None, "key": None}
                    on_gpu = False
                if on_gpu:
                    loaded += m
                    xb, yb, gpu["key"] = fetch(gpu["cache"], gpu["targets"], r_dev, gpu["key"])
                    fit(xb, yb)
                    continue
            if m == BATCH:
                fit(jax.device_put(augment(x, rng), dev), jax.device_put(targets[rows], dev))
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            if not on_gpu:
                try:
                    gpu["cache"] = jax.device_put(np.asarray(cache), dev)
                    gpu["targets"] = jax.device_put(targets, dev)
                    gpu["key"] = jax.device_put(jax.random.PRNGKey(1), dev)
                    x0, _, gpu["key"] = sample(gpu["cache"], gpu["targets"], gpu["key"])
                    x0.block_until_ready()
                    on_gpu = True
                except Exception:
                    gpu = {"cache": None, "targets": None, "order": None, "key": None}
                    on_gpu = False

            if on_gpu:
                while ctx.time_left() > stop_before:
                    x, y, gpu["key"] = sample(gpu["cache"], gpu["targets"], gpu["key"])
                    fit(x, y)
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
                    fit(jax.device_put(x, dev), jax.device_put(y, dev))
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
        pool.terminate()
        gpu = None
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

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
