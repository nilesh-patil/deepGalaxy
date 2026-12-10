"""The best file (candidate 672b10e2a09a: shifted patch tokens, dihedral augmentation, uint8 view cache moved
into GPU memory, jitted GPU sampling, bf16, hand-written AdamW, 8-view test-time mean) with ONE change to how
a galaxy becomes a sequence: random token dropping in training (PatchDropout, arXiv:2208.07220; the same idea
as the masking used for speed in arXiv:2212.00794).

The network, the shifted patch tokens, the answer (30 sigmoids, masked MSE), the augmentation, the cache
pipeline, the schedule and the test-time mean are unchanged.

Why: every gain so far has come from pushing more images through the network in the same 20 minutes, and the
network is short of steps, not overfitting. On the GPU-cache pipeline nothing on the host limits speed any
more, so the cost of a step is the GPU work: the 3840-wide layer norm and projection of every patch, and six
blocks over 64 tokens. Mean pooling of tokens is a set read-out, and attention does not care about token
order once each token carries its position. So a random subset of the tokens is still a valid, slightly
harder view of the galaxy. If each training view keeps a random 32 of its 64 tokens, the projection and all
six blocks do about half the work, and the same wall-clock time passes nearly twice as many galaxies.

What changes:
  * the model takes a second input, the indices of the tokens to keep (B, K). After the weightless shifted
    patch cut, a weightless layer gathers those K patches, and the learned position table is read at the
    same indices. Then come the same layer norm, the same single linear projection and the same blocks, with
    a mean over the K output tokens.
  * GPU phase: K = 32, a fresh random subset per image per step, drawn on the GPU.
  * the first pass (loader bound anyway) and the last 15% of the budget use all 64 tokens, so the network
    ends trained on the sequence it sees at test. The full-length step is compiled during the first pass.
  * at test all 64 tokens are kept (indices 0..63).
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

IDEA = "the best file with random token dropping in training: in the GPU phase each view keeps a random 32 of its 64 shifted-patch tokens (about half the GPU work per image, so more images per second); all 64 tokens in the first pass, the last 15% of the budget and at test"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB), random dihedral transform in training, plus 4 copies shifted 8 px diagonally (15 channels), 8x8 grid of 16 px patches, layer norm + one linear map, learned positions; in training a random 32 of the 64 tokens are kept (all 64 at test)"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the kept output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values (all 64 tokens kept) averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
KEEP = 32
FULL_FROM = 0.85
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

    class TakeTokens(layers.Layer):
        """Keep the patches at the given indices: (B, 64, D) and (B, K) -> (B, K, D). No weights."""

        def call(self, inputs):
            patches, keep = inputs
            keep = ops.cast(keep, "int32")
            b = ops.shape(patches)[0]
            k = ops.shape(keep)[1]
            d = ops.shape(patches)[2]
            idx = ops.broadcast_to(ops.expand_dims(keep, -1), (b, k, d))
            return ops.take_along_axis(patches, idx, axis=1)

    class AddPositions(layers.Layer):
        """One learned vector per grid position, read at the kept indices and added to the tokens."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_TOKENS, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, keep = inputs
            pos = ops.take(self.table, ops.cast(keep, "int32"), axis=0)
            return tokens + ops.cast(pos, tokens.dtype)

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patches")(x)
    x = TakeTokens(name="take_tokens")([x, keep])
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
    return keras.Model([image, keep], out, name="dropped_token_encoder")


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

    def done_frac():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    def n_keep_now():
        return N_TOKENS if done_frac() >= FULL_FROM else KEEP

    state = {
        "tv": [jax.device_put(np.asarray(v.value, dtype=np.float32), dev) for v in model.trainable_variables],
        "ntv": [jax.device_put(np.asarray(v.value), dev) for v in model.non_trainable_variables],
    }
    state["mom"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["sec"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["count"] = jax.device_put(np.zeros((), np.float32), dev)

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
    def sample(cache_dev, targets_dev, key, n_keep):
        key, k_rows, k_aug, k_keep = jax.random.split(key, 4)
        rows = jax.random.randint(k_rows, (BATCH,), 0, n)
        x = jnp.take(cache_dev, rows, axis=0)
        ks = jax.random.randint(k_aug, (BATCH,), 0, N_VIEWS)
        order = jnp.argsort(jax.random.uniform(k_keep, (BATCH, N_TOKENS)), axis=1)
        keep = order[:, :n_keep].astype(jnp.int32)
        return dihedral_on_gpu(x, ks), jnp.take(targets_dev, rows, axis=0), keep, key

    keep_full_np = np.ascontiguousarray(np.tile(np.arange(N_TOKENS, dtype=np.int32), (BATCH, 1)))
    keep_full_dev = jax.device_put(keep_full_np, dev)

    pending_loss = [None]

    def fit(x, y, keep):
        lr = np.float32(rate(done_frac()))
        s = state
        s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], loss = train_step(
            s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], lr, x, keep, y)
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
                fit(jax.device_put(augment(x, rng), dev), jax.device_put(targets[rows], dev), keep_full_dev)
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
                x0, _, _, key = sample(cache_dev, targets_dev, key, KEEP)
                x0.block_until_ready()
                x0, _, _, key = sample(cache_dev, targets_dev, key, N_TOKENS)
                x0.block_until_ready()
                on_gpu = True
            except Exception:
                cache_dev = targets_dev = None

            if on_gpu:
                while ctx.time_left() > stop_before:
                    x, y, keep, key = sample(cache_dev, targets_dev, key, n_keep_now())
                    fit(x, y, keep)
                cache_dev = targets_dev = None
            else:
                ready = queue.Queue(maxsize=12)

                def sampler(seed):
                    r = np.random.default_rng(seed)
                    while not stop.is_set():
                        rows = np.sort(r.integers(0, n, size=BATCH))
                        x = augment(np.asarray(cache[rows]), r)
                        perm = np.argsort(r.random((BATCH, N_TOKENS)), axis=1).astype(np.int32)
                        item = (x, targets[rows], perm)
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
                        x, y, perm = ready.get(timeout=1.0)
                    except queue.Empty:
                        continue
                    keep = np.ascontiguousarray(perm[:, :n_keep_now()])
                    fit(jax.device_put(x, dev), jax.device_put(y, dev), jax.device_put(keep, dev))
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
