"""Rebuilt from its description: the token-dropping file (the best at 300 s). Its source was not shown, so it is
built on candidate 672b10e2a09a, whose source is shown. ONE change against it: how the answer is posed.

The token-dropping base, as rebuilt here from the description:
  * The pipeline of 672b10e2a09a is kept: memmap first pass by 7 spawn workers, the uint8 cache moved to the GPU,
    jitted sampling with dihedral augmentation, hand-written AdamW via stateless_call, bf16, 8-view test mean.
  * The model has a second input, keep = (K,) int32 token ids per image.
  * A weightless SelectTokens layer picks tokens with one_hot(ids, 64) and einsum. It runs before the patch layer
    norm and the patch projection.
  * The learned (64, 192) position table is looked up at the same ids.
  * For the first 80% of the time each image keeps 32 tokens: the 16 central ones (rows and columns 2..5, which
    the dihedral group maps onto themselves) and 16 of the 48 outer ones, drawn at random per image.
  * From 80% of the time on, and at test, all 64 tokens are kept. This costs one more compile of the training
    step.

The ONE change (target): the answer layer gives 30 logits. A weightless layer applies one softmax within each
question's group of answers, in the order of ctx.questions. The loss is the masked squared error of those
probabilities against the vote fractions, which is exactly the scored cell-wise error.

Why this change:
  * On the CPU pipeline this posing beat the 30 independent sigmoids: 0.1821 against 0.1829.
  * The constraint that a question's answers share one unit of probability is then built in, rather than
    learned. In a short budget where every step counts, that leaves the network less to learn.
  * Nothing about the sequence or the cost per step changes.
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

IDEA = "token dropping (32 of 64 shifted-patch tokens for the first 80% of the time, rebuilt from its description) with the answer posed as one softmax per question trained by masked MSE on the probabilities"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between per-question softmax probabilities and the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px, RGB), random dihedral transform, plus 4 copies shifted 8 px diagonally (15 ch), 8x8 grid of 16 px patches; first 80% of training keeps 16 central + 16 random outer tokens, then and at test all 64; layer norm, linear embedding, learned positions"
FORMULATION_OUTPUT = "30 logits read from the mean of the kept output tokens, one softmax per question over its answers (10 groups); masked MSE of those probabilities against the vote fractions"
OUTPUT_RULE = "the per-question softmax probabilities (all 64 tokens kept) averaged over the 8 dihedral views of the image are the 30 vote fractions; each question's fractions sum to 1"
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
FULL_FROM = 0.8
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 5
N_ANSWERS = 30

CENTRAL = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], dtype=np.int32)
OUTER = np.array([i for i in range(N_TOKENS) if i not in set(CENTRAL.tolist())], dtype=np.int32)
N_CENTRAL = len(CENTRAL)
N_OUTER = len(OUTER)
KEEP_OUTER = 16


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


def drop_keep(rng, b):
    """(b, 32) int32 token ids: the 16 central tokens and 16 random outer tokens per image."""
    pick = np.argsort(rng.random((b, N_OUTER)), axis=1)[:, :KEEP_OUTER]
    central = np.broadcast_to(CENTRAL, (b, N_CENTRAL))
    return np.ascontiguousarray(np.concatenate([central, OUTER[pick]], axis=1).astype(np.int32))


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


def build_encoder(group_sizes):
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

    class SelectTokens(layers.Layer):
        """Keeps the tokens whose ids are given, by a one-hot einsum. No weights."""

        def call(self, inputs):
            patches, keep = inputs
            sel = ops.one_hot(keep, N_TOKENS, dtype=patches.dtype)
            return ops.einsum("bkn,bnd->bkd", sel, patches)

        def compute_output_shape(self, input_shape):
            p, k = input_shape
            return (p[0], k[1], p[2])

    class AddPositions(layers.Layer):
        """A learned (64, width) table, looked up at the kept token ids and added to the tokens."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_TOKENS, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, keep = inputs
            table = ops.cast(self.table, tokens.dtype)
            return tokens + ops.take(table, keep, axis=0)

        def compute_output_shape(self, input_shape):
            return input_shape[0]

    class QuestionSoftmax(layers.Layer):
        """A softmax within each question's group of answers. No weights."""

        def __init__(self, sizes, **kwargs):
            super().__init__(**kwargs)
            self.sizes = [int(s) for s in sizes]

        def call(self, logits):
            parts, lo = [], 0
            for s in self.sizes:
                parts.append(ops.softmax(logits[:, lo:lo + s], axis=-1))
                lo += s
            return ops.concatenate(parts, axis=-1)

        def get_config(self):
            config = super().get_config()
            config.update({"sizes": self.sizes})
            return config

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patches")(x)
    x = SelectTokens(name="select_tokens")([x, keep])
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
    logits = layers.Dense(N_ANSWERS, dtype="float32", name="answer_logits")(x)
    out = QuestionSoftmax(group_sizes, dtype="float32", name="answers")(logits)
    return keras.Model([image, keep], out, name="token_drop_question_softmax")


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
    group_sizes = [len(a) for a in ctx.questions.values()]
    assert sum(group_sizes) == N_ANSWERS
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_encoder(group_sizes)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    dev = jax.devices()[0]

    state = {
        "tv": [jax.device_put(np.asarray(v.value, dtype=np.float32), dev) for v in model.trainable_variables],
        "ntv": [jax.device_put(np.asarray(v.value), dev) for v in model.non_trainable_variables],
    }
    state["mom"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["sec"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["count"] = jax.device_put(np.zeros((), np.float32), dev)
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

    central_c = jnp.asarray(CENTRAL)
    outer_c = jnp.asarray(OUTER)

    @jax.jit
    def sample(cache_dev, targets_dev, key):
        key, k_rows, k_aug, k_keep = jax.random.split(key, 4)
        rows = jax.random.randint(k_rows, (BATCH,), 0, n)
        x = jnp.take(cache_dev, rows, axis=0)
        ks = jax.random.randint(k_aug, (BATCH,), 0, N_VIEWS)
        noise = jax.random.uniform(k_keep, (BATCH, N_OUTER))
        pick = jnp.argsort(noise, axis=1)[:, :KEEP_OUTER]
        keep = jnp.concatenate([jnp.broadcast_to(central_c, (BATCH, N_CENTRAL)), outer_c[pick]], axis=1)
        return dihedral_on_gpu(x, ks), jnp.take(targets_dev, rows, axis=0), keep.astype(jnp.int32), key

    pending_loss = [None]

    def fit(x, y, keep_drop):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        lr = np.float32(rate(done))
        keep = full_keep_dev if done >= FULL_FROM else keep_drop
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
                fit(jax.device_put(augment(x, rng), dev), jax.device_put(targets[rows], dev),
                    jax.device_put(drop_keep(rng, BATCH), dev))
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
                x0, _, _, key = sample(cache_dev, targets_dev, key)
                x0.block_until_ready()
                on_gpu = True
            except Exception:
                cache_dev = targets_dev = None

            if on_gpu:
                while ctx.time_left() > stop_before:
                    x, y, keep, key = sample(cache_dev, targets_dev, key)
                    fit(x, y, keep)
                cache_dev = targets_dev = None
            else:
                ready = queue.Queue(maxsize=12)

                def sampler(seed):
                    r = np.random.default_rng(seed)
                    while not stop.is_set():
                        rows = np.sort(r.integers(0, n, size=BATCH))
                        x = augment(np.asarray(cache[rows]), r)
                        item = (x, targets[rows], drop_keep(r, BATCH))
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
                        x, y, kp = ready.get(timeout=1.0)
                    except queue.Empty:
                        continue
                    fit(jax.device_put(x, dev), jax.device_put(y, dev), jax.device_put(kp, dev))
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

    keep_test = np.tile(np.arange(N_TOKENS, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, 1))

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch([x, keep_test]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, N_ANSWERS).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
