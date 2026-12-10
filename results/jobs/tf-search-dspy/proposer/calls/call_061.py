"""Token dropping on the GPU-cache pipeline, with ONE change: the answer is posed as one softmax per question.

This is based on the token-dropping file built on candidate 672b10e2a09a. Its source was not shown, so it is
rebuilt faithfully from its description:
  * First pass: 7 spawn loader processes decode every jpeg once. view = the central 128 px of img.reduce(2),
    i.e. the central 256 px at half resolution, uint8. They write it into a numpy memmap and return it.
    Training runs on every full batch of 128 as it arrives; the remainder is only cached.
  * After the pass the cache is copied to the GPU in fixed chunks, into one buffer updated in place. A jitted
    sampler then draws random rows and applies a random dihedral element per image. It does this with a
    precomputed (8, H*W) permutation gather. If the GPU copy fails, 4 CPU threads sample from the memmap
    instead.
  * Model: uint8 view -> /255 -> weightless shifted patch tokens. These are the view plus 4 copies shifted
    8 px diagonally, zero padded: 15 channels on an 8x8 grid of 16 px patches, 3840 numbers each. Then a
    weightless token selection by one-hot einsum, LayerNorm, Dense(192) as the one patch projection, and
    learned positions looked up at the kept ids. After that come 6 pre-norm blocks (3 heads, MLP 768), a
    final LayerNorm and the mean over the tokens. mixed_bfloat16.
  * Token dropping: for the first 80% of the time, 32 tokens are kept: the 16 central ones (rows and
    columns 2..5, a set unchanged by the dihedral group) plus 16 of the 48 outer ones, at random per image.
    From 80% on, and at test, all 64 tokens are kept.
  * A hand-written AdamW step (0.9/0.999, eps 1e-7, decoupled decay 0.05) runs through stateless_call,
    jitted with donated weights and moments. The learning rate warms up to 5e-4 over 5% of the time, then
    follows a cosine to 0. Batch 128. The loss of step i is read after step i+1 is queued.
  * At test, the mean over the 8 dihedral views of 64 padded images.

What changes (CATEGORY target): the output layer gives 30 logits as 10 groups, one softmax per question.
So the predicted fractions of a question are positive and sum to one, as the vote fractions do. Training is
still a masked MSE on the vote fractions of the asked questions. On the older float32 file this posing gave
0.1821 against 0.1829 for independent sigmoids. It costs nothing per image.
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

IDEA = "token-dropping GPU-cache file (rebuilt from its description) with the answer posed as one softmax per question over its answers, still trained by masked MSE on the vote fractions"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between the per-question softmax outputs and the vote fractions of asked questions (unasked cells masked)"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB uint8), random dihedral transform in training; view plus 4 copies shifted 8 px diagonally cut into an 8x8 grid of 16 px patches; first 80% of time 16 central + 16 random outer tokens kept, then all 64; learned positions"
FORMULATION_OUTPUT = "30 logits from the mean of the output tokens, one softmax per question over its answers (10 groups); masked MSE against the vote fractions of asked questions"
OUTPUT_RULE = "the per-question softmax probabilities, all 64 tokens kept, averaged over the 8 dihedral views (4 rotations x flip); they sum to 1 within each question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOK = GRID * GRID
SHIFT = 8
CHANNELS = 15
PATCH_DIM = PATCH * PATCH * CHANNELS
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
FULL_FROM = 0.8
KEEP_OUTER = 16
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 4
CHUNK = 4096

CENTRE_IDS = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER_IDS = np.array([i for i in range(N_TOK) if i not in set(CENTRE_IDS.tolist())], np.int32)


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


def dihedral_perms():
    """(8, H*W) int32: flat source pixel of every flat output pixel, for each dihedral element."""
    base = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW, 1)
    return np.stack([np.ascontiguousarray(dihedral(base, k)).reshape(-1) for k in range(N_VIEWS)]).astype(np.int32)


def make_ids(rng, full):
    if full:
        return np.tile(np.arange(N_TOK, dtype=np.int32), (BATCH, 1))
    pick = np.argsort(rng.random((BATCH, len(OUTER_IDS))), axis=1)[:, :KEEP_OUTER]
    centre = np.tile(CENTRE_IDS, (BATCH, 1))
    return np.concatenate([centre, OUTER_IDS[pick]], axis=1).astype(np.int32)


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return tuple(groups)


def cache_path(nbytes):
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


def build_model(groups):
    import keras
    from keras import layers, ops

    class ToUnit(layers.Layer):
        """uint8 pixels to the compute dtype, divided by 255 (no weights)."""

        def call(self, x):
            return ops.cast(x, self.compute_dtype) / 255.0

        def compute_output_shape(self, s):
            return s

    class ShiftedPatches(layers.Layer):
        """The view plus 4 diagonally shifted copies (zero padded), cut into flattened 16 px patches."""

        def call(self, x):
            p = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            views = [x]
            for dy, dx in ((-SHIFT, -SHIFT), (-SHIFT, SHIFT), (SHIFT, -SHIFT), (SHIFT, SHIFT)):
                views.append(p[:, SHIFT + dy:SHIFT + dy + VIEW, SHIFT + dx:SHIFT + dx + VIEW, :])
            z = ops.concatenate(views, axis=-1)
            z = ops.reshape(z, (-1, GRID, PATCH, GRID, PATCH, CHANNELS))
            z = ops.transpose(z, (0, 1, 3, 2, 4, 5))
            return ops.reshape(z, (-1, N_TOK, PATCH_DIM))

        def compute_output_shape(self, s):
            return (s[0], N_TOK, PATCH_DIM)

    class SelectTokens(layers.Layer):
        """Keep the tokens at the given ids (one-hot einsum, no weights)."""

        def call(self, inputs):
            x, ids = inputs
            sel = ops.cast(ops.one_hot(ids, N_TOK), x.dtype)
            return ops.einsum("bkn,bnd->bkd", sel, x)

        def compute_output_shape(self, s):
            xs, ids = s
            return (xs[0], ids[1], xs[2])

    class AddPositions(layers.Layer):
        """One learned vector per grid position, looked up at the kept ids."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_TOK, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            x, ids = inputs
            sel = ops.cast(ops.one_hot(ids, N_TOK), x.dtype)
            return x + ops.einsum("bkn,nd->bkd", sel, ops.cast(self.table, x.dtype))

        def compute_output_shape(self, s):
            return s[0]

    class GroupSoftmax(layers.Layer):
        """One softmax per question over the logits of its answers (no weights)."""

        def __init__(self, groups, **kwargs):
            super().__init__(**kwargs)
            self.groups = tuple(tuple(g) for g in groups)

        def call(self, z):
            return ops.concatenate([ops.softmax(z[:, lo:hi], axis=-1) for lo, hi in self.groups], axis=-1)

        def compute_output_shape(self, s):
            return s

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = ToUnit(name="to_unit")(image)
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
    z = layers.Dense(30, dtype="float32", name="answers")(x)
    out = GroupSoftmax(groups, dtype="float32", name="question_softmax")(z)
    return keras.Model([image, keep], out, name="dropping_encoder")


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    keras.config.set_dtype_policy("mixed_bfloat16")
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    groups = question_groups(ctx.questions)
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_model(groups)
    perms = jnp.asarray(dihedral_perms())
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    def loss_fn(tv, ntv, x, ids, y):
        pred, ntv2 = model.stateless_call(tv, ntv, [x, ids], training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        d = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        return jnp.sum(d * d) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0), ntv2

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def train_step(tv, mom, vel, ntv, x, ids, y, lr, t):
        (loss, ntv2), grads = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, x, ids, y)
        b1, b2, eps = 0.9, 0.999, 1e-7
        c1 = 1.0 - b1 ** t
        c2 = 1.0 - b2 ** t
        new_m = [b1 * m + (1.0 - b1) * g for m, g in zip(mom, grads)]
        new_v = [b2 * v + (1.0 - b2) * g * g for v, g in zip(vel, grads)]
        new_w = [w - lr * (m / c1) / (jnp.sqrt(v / c2) + eps) - lr * WEIGHT_DECAY * w
                 for w, m, v in zip(tv, new_m, new_v)]
        return new_w, new_m, new_v, ntv2, loss

    @jax.jit
    def augment_dev(x, ks, pm):
        b = x.shape[0]
        flat = x.reshape(b, VIEW * VIEW, 3)
        out = jax.vmap(lambda img, p: img[p])(flat, pm[ks])
        return out.reshape(b, VIEW, VIEW, 3)

    @jax.jit
    def sample_dev(buf, tgt, rows, ks, pm):
        x = jnp.take(buf, rows, axis=0)
        return augment_dev(x, ks, pm), jnp.take(tgt, rows, axis=0)

    @partial(jax.jit, donate_argnums=(0,))
    def put(buf, chunk, start):
        z = jnp.zeros((), jnp.int32)
        return jax.lax.dynamic_update_slice(buf, chunk, (start, z, z, z))

    st = {
        "tv": [jnp.array(v.value) for v in model.trainable_variables],
        "ntv": [jnp.array(v.value) for v in model.non_trainable_variables],
        "t": 0,
        "prev": None,
    }
    st["m"] = [jnp.zeros_like(w) for w in st["tv"]]
    st["v"] = [jnp.zeros_like(w) for w in st["tv"]]
    rng = np.random.default_rng(0)
    id_rng = np.random.default_rng(1)

    def fit(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        ids = make_ids(id_rng, done >= FULL_FROM)
        st["t"] += 1
        st["tv"], st["m"], st["v"], st["ntv"], loss = train_step(
            st["tv"], st["m"], st["v"], st["ntv"], x, ids, y,
            np.float32(rate(done)), np.float32(st["t"]))
        if st["prev"] is not None:
            ctx.step(BATCH, float(st["prev"]))
        st["prev"] = loss

    stop = threading.Event()
    threads = []
    gbuf = None
    try:
        # --- first pass: decode every image once, fill the memmap, train on what arrives ---
        order = rng.permutation(n)
        chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
        pending, nxt = deque(), 0
        while ctx.time_left() > stop_before and (pending or nxt < len(chunks)):
            while len(pending) < 24 and nxt < len(chunks):
                pending.append(pool.apply_async(_load_and_store, (chunks[nxt],)))
                nxt += 1
            rows, x = pending.popleft().get()
            if len(rows) == BATCH:
                ks = rng.integers(0, N_VIEWS, size=BATCH).astype(np.int32)
                fit(augment_dev(x, ks, perms), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before + 20:
            # --- copy the cache to the GPU in fixed chunks into one buffer ---
            try:
                n_pad = -(-n // CHUNK) * CHUNK
                gbuf = jnp.zeros((n_pad, VIEW, VIEW, 3), jnp.uint8)
                for lo in range(0, n, CHUNK):
                    part = np.asarray(cache[lo:lo + CHUNK])
                    if len(part) < CHUNK:
                        part = np.concatenate([part, np.zeros((CHUNK - len(part), VIEW, VIEW, 3), np.uint8)])
                    gbuf = put(gbuf, part, np.int32(lo))
                gbuf.block_until_ready()
                gtgt = jnp.asarray(targets)
            except Exception:
                gbuf = None

            if gbuf is not None:
                while ctx.time_left() > stop_before:
                    rows = rng.integers(0, n, size=BATCH).astype(np.int32)
                    ks = rng.integers(0, N_VIEWS, size=BATCH).astype(np.int32)
                    x, y = sample_dev(gbuf, gtgt, rows, ks, perms)
                    fit(x, y)
            else:
                ready = queue.Queue(maxsize=8)

                def sampler(seed):
                    r = np.random.default_rng(seed)
                    while not stop.is_set():
                        rows = np.sort(r.integers(0, n, size=BATCH))
                        item = (np.asarray(cache[rows]), targets[rows])
                        while not stop.is_set():
                            try:
                                ready.put(item, timeout=0.5)
                                break
                            except queue.Full:
                                continue

                for s in range(SAMPLER_THREADS):
                    th = threading.Thread(target=sampler, args=(1000 + s,), daemon=True)
                    th.start()
                    threads.append(th)
                while ctx.time_left() > stop_before:
                    try:
                        xh, y = ready.get(timeout=1.0)
                    except queue.Empty:
                        continue
                    ks = rng.integers(0, N_VIEWS, size=BATCH).astype(np.int32)
                    fit(augment_dev(xh, ks, perms), y)
        if st["prev"] is not None:
            ctx.step(BATCH, float(st["prev"]))
            st["prev"] = None
    finally:
        stop.set()
        for th in threads:
            th.join(timeout=5)
        pool.terminate()
        gbuf = None
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    for var, val in zip(model.trainable_variables, st["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, st["ntv"]):
        var.assign(val)
    tv_final, ntv_final = st["tv"], st["ntv"]

    @jax.jit
    def forward(tv, ntv, x, ids):
        out, _ = model.stateless_call(tv, ntv, [x, ids], training=False)
        return out.astype(jnp.float32)

    all_ids = np.tile(np.arange(N_TOK, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, 1))
    blank = np.zeros((VIEW, VIEW, 3), np.uint8)

    def predict(images):
        k_imgs = len(images)
        base = [view(im) for im in images] + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.uint8)
        out = np.asarray(forward(tv_final, ntv_final, x, all_ids), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
