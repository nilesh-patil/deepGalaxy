"""The best file (candidate 672b10e2a09a: shifted patch tokens, dihedral augmentation, uint8 view cache on the GPU,
bf16, 8-view test-time mean) with ONE change to how a galaxy becomes the sequence: in training, the encoder sees
a random half of the 64 tokens of every image.

The network, the answer (30 sigmoids, masked MSE), the augmentation, the GPU sampling, the optimiser and the
test-time mean are unchanged. At test time the model sees all 64 tokens.

Why: every gain so far came from showing the network more galaxies in the same 20 minutes. The training loss
still ends at about the validation MSE, so the network is short of steps, not overfitting. With the cache on the
GPU the speed rose only from about 7,400 to about 7,650 images/s, and doubling the batch earlier gave only 6%
more. So the cost is now the work the GPU does per image, and that work grows with the number of tokens. A
transformer handles any set of tokens, so it can train on a random subset of them. Dropping 50% of the tokens
before the patch projection roughly halves the work per image. Because each shifted-patch token already carries
its neighbours' pixels, half the tokens still cover most of the galaxy. The random subset is also a fresh
augmentation of every galaxy on every visit. The mean of the output tokens over a random half is an unbiased
estimate of the mean over all of them, so the read-out keeps its meaning. To remove the remaining mismatch
between half and full sequences, the last 20% of the budget (low learning rate on the cosine) trains on all
64 tokens, the same sequence the model sees at test time. This follows the token-dropping results of
masked-encoder training (arXiv:2111.06377 and later work), without a decoder.

What changes:
  * a weightless layer after the shifted-patch cut: in training it draws a random permutation of the 64
    positions per image (keras.random with a seed generator, so it runs inside the jitted step) and keeps the
    first 32. Outside training it keeps all 64 in order. It returns the kept patches and their grid positions.
  * the patch layer norm and the projection run on the kept patches only. The learned position table (one row
    per grid cell) is indexed by the kept positions.
  * two jitted training steps: one with training=True (32 tokens) up to 80% of the budget, one with
    training=False (64 tokens, nothing else in the network depends on the training flag) after that.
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

IDEA = "the best file with token dropping: in training the encoder sees a random 32 of the 64 shifted-patch tokens of every image (cut before the patch projection, so a step costs about half), with all 64 tokens for the last 20% of the budget and at test time"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB, pixel/255), random dihedral transform in training, concatenated with 4 copies shifted 8 px along the diagonals (15 channels), cut into an 8x8 grid of 16 px patches; in training a random 32 of the 64 patches per image are kept (all 64 in the last 20% of the budget and at test); each kept 3840-number patch is layer-normalised and linearly embedded, learned position of its grid cell"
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

    class TokenSubset(layers.Layer):
        """In training a random `keep` of the tokens of every image, else all of them in order. No weights.
        Returns the kept tokens and their grid positions."""

        def __init__(self, keep, **kwargs):
            super().__init__(**kwargs)
            self.keep = int(keep)
            self.seed_generator = keras.random.SeedGenerator(7)

        def call(self, tokens, training=None):
            b = ops.shape(tokens)[0]
            t = ops.shape(tokens)[1]
            d = ops.shape(tokens)[2]
            if training:
                scores = keras.random.uniform((b, t), dtype="float32", seed=self.seed_generator)
                idx = ops.argsort(scores, axis=1)[:, :self.keep]
            else:
                idx = ops.broadcast_to(ops.expand_dims(ops.arange(t), 0), (b, t))
            idx = ops.cast(idx, "int32")
            rows = idx + ops.expand_dims(ops.arange(b, dtype="int32") * t, 1)
            flat = ops.reshape(tokens, (-1, d))
            sub = ops.take(flat, ops.reshape(rows, (-1,)), axis=0)
            sub = ops.reshape(sub, (b, -1, d))
            return sub, idx

        def get_config(self):
            config = super().get_config()
            config.update({"keep": self.keep})
            return config

    class PositionsAt(layers.Layer):
        """One learned vector per grid cell, added to each token at the cell it came from."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_TOKENS, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, idx = inputs
            pos = ops.take(self.table, idx, axis=0)
            return tokens + ops.cast(pos, tokens.dtype)

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patches")(x)
    x, idx = TokenSubset(KEEP, name="token_subset")(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
    x = PositionsAt(name="positions")([x, idx])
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
    return keras.Model(image, out, name="dropped_token_encoder")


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

    def make_step(training):
        def loss_fn(tv, ntv, x, y):
            pred, ntv_new = model.stateless_call(tv, ntv, x, training=training)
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

    step_dropped = make_step(True)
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
        step = step_full if done >= FULL_FROM else step_dropped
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
