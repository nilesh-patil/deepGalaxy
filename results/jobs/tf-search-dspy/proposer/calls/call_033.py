"""The best file (candidate 672b10e2a09a: shifted patch tokens, dihedral augmentation, uint8 view cache moved to
the GPU, jitted sampling, bf16, 8-view test-time mean) with ONE change to the tokenisation: which of the 64
tokens of an image enter the sequence during training.

The view, the shifted patch cut, the network, the answer (30 sigmoids, masked MSE), the augmentation, the
optimiser, the schedule and the test-time mean are unchanged. At test all 64 tokens are used, as before.

Why: every gain so far came from more optimiser steps on more images in the same 20 minutes. The training loss
still ends near the validation MSE, so the network is short of steps, not over-fitting. With the cache on the
GPU, the host no longer sets the pace; the transformer's own cost per image does. That cost is roughly linear
in the number of tokens. Patch dropout (arXiv:2208.07220) and masked autoencoders (arXiv:2111.06377) show a
plain transformer can be trained on a random subset of its patch tokens, at a proportionally lower cost, and
still be read out on the full set. The galaxy sits in the middle of the view, so the central 4x4 block of tokens
(the central 64 px of the 128 px view) is always kept. Of the 48 outer tokens, which hold the outskirts and the
sky, a random 16 are kept per image and step. The 32-token sequence halves the attention and MLP work. It also
adds a cheap, label-preserving augmentation: a different subset of the outskirts every time.

What changes:
  * the model takes a second input, the indices of the tokens to keep (int32, any length). A weightless layer
    gathers those flattened shifted patches before the layer norm and the one linear patch projection. The
    learned position table is indexed with the same indices, so each kept token keeps its own position.
  * for the first 75% of the budget every training image keeps the 16 central + 16 random outer tokens.
    After that, all 64 are kept, so the network adapts to the full sequence that it sees at test.
  * the full-length step is compiled once at the very first step, during the loader-bound first pass. The
    switch later on then costs no compilation.
  * predict passes all 64 indices.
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

IDEA = "the best file with token dropping in training: for the first 75% of the budget each image keeps its central 4x4 tokens plus 16 random outer ones (32 of 64), halving the cost per image; all 64 tokens afterwards and at test"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB), random dihedral transform in training, plus 4 copies shifted 8 px diagonally (15 ch), 8x8 grid of 16 px patches, layer norm + linear embedding, learned positions; first 75% of training keeps 32 tokens (central 4x4 + 16 random outer), then all 64"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the kept output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values (all 64 tokens kept) averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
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
DROP_UNTIL = 0.75
KEEP_OUTER = 16
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 5

CENTRE_IDX = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], dtype=np.int32)
OUTER_IDX = np.array([i for i in range(N_TOKENS) if i not in set(CENTRE_IDX.tolist())], dtype=np.int32)
N_CENTRE = len(CENTRE_IDX)
N_OUTER = len(OUTER_IDX)
N_KEEP = N_CENTRE + KEEP_OUTER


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

    class TokenGather(layers.Layer):
        """Keeps the tokens listed in keep (B, K) out of (B, 64, D). No weights."""

        def call(self, tokens, keep):
            b = ops.shape(tokens)[0]
            flat = ops.reshape(tokens, (-1, PATCH_DIM))
            offsets = ops.arange(b, dtype="int32")[:, None] * N_TOKENS
            return ops.take(flat, ops.cast(keep, "int32") + offsets, axis=0)

    class AddPositions(layers.Layer):
        """One learned vector per grid position, looked up by the index of each kept token."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.table = self.add_weight(shape=(N_TOKENS, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens, keep):
            pos = ops.take(self.table, ops.cast(keep, "int32"), axis=0)
            return tokens + ops.cast(pos, tokens.dtype)

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patches")(x)
    x = TokenGather(name="token_gather")(x, keep)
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
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(n_outputs, activation=output_activation, dtype="float32", name="answers")(x)
    return keras.Model([image, keep], out, name="shifted_patch_encoder_token_drop")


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
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    dev = jax.devices()[0]

    state = {
        "tv": [jax.device_put(np.asarray(v.value, dtype=np.float32), dev) for v in model.trainable_variables],
        "ntv": [jax.device_put(np.asarray(v.value), dev) for v in model.non_trainable_variables],
    }
    state["mom"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["sec"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["count"] = jax.device_put(np.zeros((), np.float32), dev)

    centre_np = CENTRE_IDX.copy()
    outer_np = OUTER_IDX.copy()

    def make_keep(key, b):
        u = jax.random.uniform(key, (b, N_OUTER))
        pick = jnp.argsort(u, axis=1)[:, :KEEP_OUTER]
        outer = jnp.asarray(outer_np)[pick]
        centre = jnp.broadcast_to(jnp.asarray(centre_np), (b, N_CENTRE))
        return jnp.concatenate([centre, outer], axis=1).astype(jnp.int32)

    def full_keep(b):
        return jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32), (b, N_TOKENS))

    @jax.jit
    def draw_keep(key):
        key, sub = jax.random.split(key)
        return make_keep(sub, BATCH), key

    full_keep_dev = jax.device_put(np.tile(np.arange(N_TOKENS, dtype=np.int32), (BATCH, 1)), dev)

    def loss_fn(tv, ntv, x, keep, y):
        pred, ntv_new = model.stateless_call(tv, ntv, [x, keep], training=True)
        pred = jnp.asarray(pred, jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv_new

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    @partial(jax.jit, donate_argnums=(0, 2, 3))
    def train_step(tv, ntv, mom, sec, count, lr, x, keep, y):
        (loss, ntv_new), grads = grad_fn(tv, ntv, x, keep, y)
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

    @partial(jax.jit, static_argnums=(3,))
    def sample(cache_dev, targets_dev, key, drop):
        key, k_rows, k_aug, k_keep = jax.random.split(key, 4)
        rows = jax.random.randint(k_rows, (BATCH,), 0, n)
        x = jnp.take(cache_dev, rows, axis=0)
        ks = jax.random.randint(k_aug, (BATCH,), 0, N_VIEWS)
        keep = make_keep(k_keep, BATCH) if drop else full_keep(BATCH)
        return dihedral_on_gpu(x, ks), jnp.take(targets_dev, rows, axis=0), keep, key

    def done_fraction():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    def dropping():
        return done_fraction() < DROP_UNTIL

    pending_loss = [None]

    def fit(x, y, keep):
        lr = np.float32(rate(done_fraction()))
        s = state
        s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], loss = train_step(
            s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], lr, x, keep, y)
        if pending_loss[0] is not None:
            ctx.step(BATCH, float(pending_loss[0]))
        pending_loss[0] = loss

    host_key = [jax.device_put(jax.random.PRNGKey(2), dev)]

    def host_keep(first):
        if first or not dropping():
            return full_keep_dev
        keep, host_key[0] = draw_keep(host_key[0])
        return keep

    stop = threading.Event()
    threads = []
    try:
        rng = np.random.default_rng(0)
        order = rng.permutation(n)
        chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
        pending, nxt = deque(), 0
        first = True
        while ctx.time_left() > stop_before and (pending or nxt < len(chunks)):
            while len(pending) < 48 and nxt < len(chunks):
                pending.append(pool.apply_async(_load_and_store, (chunks[nxt],)))
                nxt += 1
            rows, x = pending.popleft().get()
            if len(rows) == BATCH:
                fit(jax.device_put(augment(x, rng), dev), jax.device_put(targets[rows], dev), host_keep(first))
                first = False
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
                x0, _, _, key = sample(cache_dev, targets_dev, key, True)
                x0.block_until_ready()
                on_gpu = True
            except Exception:
                cache_dev = targets_dev = None

            if on_gpu:
                while ctx.time_left() > stop_before:
                    x, y, keep, key = sample(cache_dev, targets_dev, key, dropping())
                    fit(x, y, keep)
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
                    fit(jax.device_put(x, dev), jax.device_put(y, dev), host_keep(False))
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

    keep_pred = np.ascontiguousarray(np.tile(np.arange(N_TOKENS, dtype=np.int32), (PREDICT_BATCH * N_VIEWS, 1)))

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch([x, keep_pred]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
