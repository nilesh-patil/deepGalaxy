"""The best file (candidate 672b10e2a09a: shifted patch tokens, dihedral augmentation, uint8 view cache moved
to GPU memory, jitted GPU sampling, bf16, hand-written AdamW, 8-view test-time mean) with ONE change to the
tokenisation: which tokens a training step sees.

The sequence at test (all 64 shifted-patch tokens), the network, the answer (30 sigmoids, masked MSE), the
augmentation, the schedule and the test-time mean are unchanged.

Why: every gain so far came from more images in the same wall-clock time. The network is still short of
steps: training loss ends near the validation MSE. Moving sampling to the GPU removed the host bottleneck.
The GPU pipeline now runs at about the speed the CPU pipeline reached without shifted patches, so what remains
is GPU work per image. That work is linear in the number of tokens: the 3840 -> 192 patch projection and the
6 blocks are almost all per-token matmuls, and attention over 64 tokens is cheap. If each training step keeps
a random half of the tokens (as in masked-autoencoder encoders and FLIP-style training), the projection and
every block run on 32 tokens. That is about half the work per image, so close to twice the images in the
budget. Each galaxy is then seen under a different random subset of tokens on every visit, which is also a
strong, label-preserving augmentation for a network that sees each image many times.
To remove the gap between training on 32 tokens and testing on 64, the last 10% of the budget (where the
cosine schedule is already low) trains on all 64 tokens. Prediction always uses all 64.

What changes:
  * the model takes a second input: the indices of the tokens to keep, shape (batch, K), int32.
  * a weightless layer gathers those K flattened shifted patches out of the 64 (plain gather) before the
    layer norm and the one linear patch projection. The learned position table (64 rows) is gathered with
    the same indices, so each kept token still carries its own position.
  * the jitted training step draws the indices itself on the GPU (argsort of uniform noise, first 32 per image).
    A second jitted step with K = 64 is used from 90% of the budget on.
  * predict passes all 64 indices.
  * the read-out is the mean over the output tokens, written as a small weightless layer.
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

IDEA = "the best file with random token dropping in training: each step keeps a random 32 of the 64 shifted-patch tokens (half the GPU work per image, so about twice the images), all 64 tokens in the last 10% of the budget and at test"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB), random dihedral transform, + 4 copies shifted 8 px diagonally (15 channels), 8x8 grid of 16 px patches, layer norm + linear embedding, learned positions; training keeps a random 32 of the 64 tokens (all 64 in the last 10% and at test)"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values (all 64 tokens) averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
KEEP = 32
FULL_FROM = 0.9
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

        def compute_output_shape(self, input_shape):
            return (input_shape[0], N_TOKENS, PATCH_DIM)

    class TakeTokens(layers.Layer):
        """Gathers the kept tokens: (B, 64, D) and (B, K) indices -> (B, K, D). No weights."""

        def call(self, inputs):
            patches, keep = inputs
            shape = ops.shape(patches)
            b, n, d = shape[0], shape[1], shape[2]
            flat = ops.reshape(patches, (-1, d))
            offsets = ops.expand_dims(ops.arange(b, dtype="int32") * n, 1)
            idx = ops.cast(keep, "int32") + offsets
            return ops.take(flat, idx, axis=0)

        def compute_output_shape(self, input_shape):
            p, k = input_shape
            return (p[0], k[1], p[2])

    class AddPositions(layers.Layer):
        """One learned vector per grid position (64 rows), gathered with the kept indices and added."""

        def __init__(self, n_positions, width, **kwargs):
            super().__init__(**kwargs)
            self.n_positions = int(n_positions)
            self.width = int(width)

        def build(self, input_shape):
            self.table = self.add_weight(shape=(self.n_positions, self.width), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, keep = inputs
            table = ops.convert_to_tensor(self.table)
            pos = ops.take(table, ops.cast(keep, "int32"), axis=0)
            return tokens + ops.cast(pos, tokens.dtype)

        def compute_output_shape(self, input_shape):
            return input_shape[0]

        def get_config(self):
            config = super().get_config()
            config.update({"n_positions": self.n_positions, "width": self.width})
            return config

    class MeanTokens(layers.Layer):
        """Mean over the token axis. No weights."""

        def call(self, x):
            return ops.mean(x, axis=1)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[2])

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patches")(x)
    x = TakeTokens(name="take_tokens")([x, keep])
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
    x = AddPositions(N_TOKENS, WIDTH, name="positions")([x, keep])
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
    out = layers.Dense(n_outputs, activation=output_activation, dtype="float32", name="answers")(x)
    return keras.Model([image, keep], out, name="token_drop_encoder")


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
    state["key"] = jax.device_put(jax.random.PRNGKey(2), dev)

    def loss_fn(tv, ntv, x, idx, y):
        pred, ntv_new = model.stateless_call(tv, ntv, [x, idx], training=True)
        pred = jnp.asarray(pred, jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv_new

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def make_step(keep):
        @partial(jax.jit, donate_argnums=(0, 2, 3))
        def train_step(tv, ntv, mom, sec, count, lr, x, y, key):
            key, sub = jax.random.split(key)
            b = x.shape[0]
            if keep < N_TOKENS:
                noise = jax.random.uniform(sub, (b, N_TOKENS))
                idx = jnp.argsort(noise, axis=1)[:, :keep].astype(jnp.int32)
            else:
                idx = jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32), (b, N_TOKENS))
            (loss, ntv_new), grads = grad_fn(tv, ntv, x, idx, y)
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
            return new_tv, ntv_new, new_mom, new_sec, count, key, loss

        return train_step

    step_drop = make_step(KEEP)
    step_full = make_step(N_TOKENS)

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
        step = step_full if done >= FULL_FROM else step_drop
        s = state
        s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], s["key"], loss = step(
            s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], lr, x, y, s["key"])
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

    all_tokens = np.ascontiguousarray(
        np.broadcast_to(np.arange(N_TOKENS, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, N_TOKENS)))

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch([x, all_tokens]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
