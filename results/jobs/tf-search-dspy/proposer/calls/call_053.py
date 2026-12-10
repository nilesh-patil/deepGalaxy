"""The best file (candidate 672b10e2a09a: shifted patch tokens, dihedral augmentation, uint8 view cache moved
to the GPU, bf16, hand-written AdamW step, 8-view test-time mean) with ONE change to how a galaxy becomes the
sequence during training: random token dropping.

The view, the shifted patch tokens, the network, the answer (30 sigmoids, masked MSE), the augmentation, the
schedule, the GPU cache pipeline and the test-time mean are unchanged. At test time the model sees all 64 tokens.

Why: every gain so far came from more optimiser steps in the same wall-clock time; the training loss still ends
near the validation MSE, so the network is short of steps, not overfitting. Now that sampling runs on the GPU,
the GPU sets the speed, and almost all of its work scales with the number of tokens. Keeping a random half of
the tokens for each image (arXiv:2208.07220, arXiv:2212.00794) roughly halves the cost of a step. Each shifted
patch token already carries its neighbours' pixels, so a random half of them still covers most of the galaxy,
and a fresh random subset every visit is a strong augmentation of its own.

What changes:
  * a weightless layer after the shifted patch cut keeps a random 32 of the 64 patches of each image
    (independent per image, uniform without replacement) and passes on their indices; the patch norm and the
    one linear patch projection run only on the kept patches, and the learned position table is gathered at
    those indices, so every kept token keeps its own position. In inference mode it keeps all 64.
  * for the first 80% of the budget the training step runs with dropping; for the last 20% (learning rate
    already low on the cosine) a second jitted step trains on all 64 tokens, so the network adapts to the
    full sequence it sees at test time. The first call of that step compiles it once.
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

IDEA = "the best file with random token dropping in training: each image keeps a random 32 of its 64 shifted-patch tokens (with their positions) for the first 80% of the budget, all 64 after, so a step costs about half"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB), random dihedral transform in training, plus 4 copies shifted 8 px diagonally (15 channels), 8x8 grid of 16 px patches, layer norm + linear embedding, learned positions; in training a random 32 of the 64 tokens per image are kept for the first 80% of the budget"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values (all 64 tokens) averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
KEEP = 32
FULL_FROM = 0.8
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

    class TokenDrop(layers.Layer):
        """In training keeps a random subset of the patches of each image; returns (patches, their indices).
        In inference keeps all patches. No trained weights."""

        def __init__(self, keep, **kwargs):
            super().__init__(**kwargs)
            self.keep = int(keep)
            self.seed_gen = keras.random.SeedGenerator(7)

        def call(self, patches, training=None):
            b = ops.shape(patches)[0]
            if training:
                noise = keras.random.uniform((b, N_TOKENS), dtype="float32", seed=self.seed_gen)
                idx = ops.cast(ops.argsort(noise, axis=-1)[:, :self.keep], "int32")
                gidx = ops.broadcast_to(ops.expand_dims(idx, -1), (b, self.keep, PATCH_DIM))
                return [ops.take_along_axis(patches, gidx, axis=1), idx]
            idx = ops.broadcast_to(ops.expand_dims(ops.arange(N_TOKENS, dtype="int32"), 0), (b, N_TOKENS))
            return [patches, idx]

    class AddPositions(layers.Layer):
        """One learned vector per grid position, gathered at each token's index and added to it."""

        def __init__(self, n, width, **kwargs):
            super().__init__(**kwargs)
            self.table = self.add_weight(shape=(n, width), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens, idx):
            pos = ops.take(self.table, idx, axis=0)
            return tokens + ops.cast(pos, tokens.dtype)

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patches")(x)
    x, idx = TokenDrop(KEEP, name="token_drop")(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
    x = AddPositions(N_TOKENS, WIDTH, name="positions")(x, idx)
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
    return keras.Model(image, out, name="token_drop_encoder")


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

    def make_step(drop_tokens):
        def loss_fn(tv, ntv, x, y):
            pred, ntv_new = model.stateless_call(tv, ntv, x, training=drop_tokens)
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

        return train_step

    step_drop = make_step(True)
    step_full = make_step(False)

    def dihedral_on_gpu(x, ks):
        variants = []
        for k in range(N_VIEWS):
            v = jnp.rot90(x, k % 4, axes=(1, 2))
            if k >= 4:
                v = jnp.flip(v, axis=2)
            variants.append(v)
        stacked = jnp.stack(variants)
        return stacked[ks, jnp.arange(x.shape[0])]

    @jax.jit
    def sample(cache_dev, targets_dev, key):
        key, k_rows, k_aug = jax.random.split(key, 3)
        rows = jax.random.randint(k_rows, (BATCH,), 0, n)
        x = jnp.take(cache_dev, rows, axis=0)
        ks = jax.random.randint(k_aug, (BATCH,), 0, N_VIEWS)
        return dihedral_on_gpu(x, ks), jnp.take(targets_dev, rows, axis=0), key

    pending_loss = [None]

    def fit(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        lr = np.float32(rate(done))
        step = step_drop if done < FULL_FROM else step_full
        s = state
        s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], loss = step(
            s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], lr, x, y)
        if pending_loss[0] is not None:
            ctx.step(BATCH, float(pending_loss[0]))
        pending_loss[0] = loss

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
                fit(jax.device_put(augment(x, rng), dev), jax.device_put(targets[rows], dev))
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
                x0, _, key = sample(cache_dev, targets_dev, key)
                x0.block_until_ready()
                on_gpu = True
            except Exception:
                cache_dev = targets_dev = None

            if on_gpu:
                while ctx.time_left() > stop_before:
                    x, y, key = sample(cache_dev, targets_dev, key)
                    fit(x, y)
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
                    fit(jax.device_put(x, dev), jax.device_put(y, dev))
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
