"""Token dropping on the GPU-cache pipeline, with ONE change: the answer is one softmax per question,
trained by masked MSE on the vote fractions.

The source of the base files was not shown. This file rebuilds them faithfully from their description:
the current best pipeline (672b10e2a09a) plus the token dropping that gave 0.1861 in 300 s runs.
  * First pass: 7 spawn workers decode every image once. The view is the central 128 px of img.reduce(2),
    uint8. The workers write the views into a numpy memmap and return them. Training runs on each full
    batch of 128 as it arrives; the short remainder is only cached.
  * After the pass: the pool is stopped and the cache is copied to the GPU in chunks, with an in-place
    dynamic_update_slice into a preallocated buffer. A jitted fetch draws random rows from it. If the GPU
    copy fails, 3 CPU threads sample from the memmap instead.
  * The random dihedral element per image and the token choice are made inside the jitted training step.
    The dihedral element is a precomputed (8, H*W) pixel permutation gather.
  * Model: uint8 view -> /255 -> weightless shifted patch tokens (the view plus 4 copies shifted 8 px
    diagonally, zero padded, 15 bands, 8x8 grid of 16 px patches, 3840 numbers each) -> weightless
    one-hot token selection -> LayerNorm -> Dense(192) patch projection -> learned positions looked up
    at the kept ids -> 6 pre-norm blocks (3 heads, MLP 768) -> LayerNorm -> mean over tokens ->
    Dense(30, float32). Mixed bfloat16.
  * Token dropping: for the first 80% of the time the sequence keeps 32 of the 64 tokens. These are the
    16 centre tokens (rows and columns 2..5, invariant under the dihedral group) plus 16 of the 48 outer
    tokens chosen at random per image. From 80% on, and at test, all 64 tokens are kept.
  * Hand-written AdamW over model.stateless_call: beta 0.9/0.999, eps 1e-7, decoupled weight decay
    0.05. The learning rate warms up to 5e-4 over 5% of the time, then follows a cosine to 0. Batch 128.
    The loss of step i is read after step i+1 is queued.
  * Test: the mean over the 8 dihedral views, with all 64 tokens.

What changes (target): the 30 outputs are split into the 10 questions, and a softmax is taken within
each question. The fractions of every question therefore sum to 1, as the volunteer fractions do. The
loss stays a masked MSE against the vote fractions of the asked questions, so every scored cell counts
the same in training as in the score. On the older pipeline this posing gave 0.1821 against 0.1829
for the 30 sigmoids. It adds no per-image work and no compilation.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "token-dropping GPU-cache file (16 centre + 16 random outer of 64 tokens for 80% of the time, all 64 after) with the answer posed as one softmax per question, trained by masked MSE on the vote fractions"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between the per-question softmax fractions and the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px uint8 RGB), random dihedral transform; shifted patch tokens (view + 4 diagonal 8 px shifts, 15 bands) on an 8x8 grid of 16 px patches; 16 centre + 16 random outer tokens kept for 80% of the time, all 64 after; learned positions"
FORMULATION_OUTPUT = "30 outputs read from the mean of the output tokens, split into the 10 questions with one softmax per question; masked MSE against the vote fractions of asked questions"
OUTPUT_RULE = "the per-question softmax fractions (each question sums to 1), averaged over the 8 dihedral views with all 64 tokens, are the 30 vote fractions"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOK = GRID * GRID
SHIFT = 8
BANDS = 15
PATCH_DIM = PATCH * PATCH * BANDS
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-7
FULL_FROM = 0.8
N_OUTER_KEEP = 16
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 3
UPLOAD_CHUNK = 4096


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(v, k):
    """Element k (0..7) of the dihedral group applied to the first two axes."""
    v = np.rot90(v, k % 4, axes=(0, 1))
    if k >= 4:
        v = np.flip(v, axis=1)
    return v


def centre_and_outer_ids():
    grid = np.arange(N_TOK).reshape(GRID, GRID)
    inner = np.zeros((GRID, GRID), bool)
    inner[2:6, 2:6] = True
    return grid[inner].astype(np.int32), grid[~inner].astype(np.int32)


def pixel_permutations():
    idx = np.arange(VIEW * VIEW).reshape(VIEW, VIEW)
    return np.stack([np.ascontiguousarray(dihedral(idx, k)).ravel() for k in range(N_VIEWS)]).astype(np.int32)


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


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


def build_model(groups):
    import keras
    from keras import layers, ops

    class ToUnit(layers.Layer):
        """uint8 pixels to compute-dtype values in 0..1."""

        def call(self, x):
            return ops.cast(x, self.compute_dtype) / 255.0

        def compute_output_shape(self, shape):
            return shape

    class ShiftedPatches(layers.Layer):
        """The view plus 4 diagonally shifted copies (15 bands), cut into flattened 16 px patches."""

        def call(self, x):
            p = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            views = [x]
            for dy, dx in ((-SHIFT, -SHIFT), (-SHIFT, SHIFT), (SHIFT, -SHIFT), (SHIFT, SHIFT)):
                views.append(p[:, SHIFT + dy:SHIFT + dy + VIEW, SHIFT + dx:SHIFT + dx + VIEW, :])
            z = ops.concatenate(views, axis=-1)
            z = ops.reshape(z, (-1, GRID, PATCH, GRID, PATCH, BANDS))
            z = ops.transpose(z, (0, 1, 3, 2, 4, 5))
            return ops.reshape(z, (-1, N_TOK, PATCH_DIM))

        def compute_output_shape(self, shape):
            return (shape[0], N_TOK, PATCH_DIM)

    class SelectTokens(layers.Layer):
        """Keep the tokens listed in ids (one-hot einsum, no weights)."""

        def call(self, tokens, ids):
            oh = ops.one_hot(ids, N_TOK, dtype=tokens.dtype)
            return ops.einsum("bkn,bnd->bkd", oh, tokens)

        def compute_output_shape(self, tokens_shape, ids_shape):
            return (tokens_shape[0], ids_shape[1], tokens_shape[2])

    class AddPositions(layers.Layer):
        """A learned vector per grid position, looked up at the kept ids."""

        def __init__(self, **kw):
            super().__init__(**kw)
            self.table = self.add_weight(shape=(N_TOK, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens, ids):
            pos = ops.take(ops.cast(self.table, tokens.dtype), ids, axis=0)
            return tokens + pos

        def compute_output_shape(self, tokens_shape, ids_shape):
            return tokens_shape

    class GroupSoftmax(layers.Layer):
        """One softmax over the answers of each question."""

        def __init__(self, groups, **kw):
            super().__init__(**kw)
            self.groups = [tuple(g) for g in groups]

        def call(self, z):
            return ops.concatenate([ops.softmax(z[:, lo:hi], axis=-1) for lo, hi in self.groups], axis=-1)

        def compute_output_shape(self, shape):
            return shape

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = ToUnit(name="to_unit")(image)
    x = ShiftedPatches(name="shifted_patch_tokens")(x)
    x = SelectTokens(name="select_tokens")(x, keep)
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
    z = layers.Dense(30, dtype="float32", name="answers")(x)
    out = GroupSoftmax(groups, dtype="float32", name="question_softmax")(z)
    return keras.Model([image, keep], out, name="token_drop_encoder")


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    import keras
    import jax
    import jax.numpy as jnp

    keras.config.set_dtype_policy("mixed_bfloat16")
    keras.utils.set_random_seed(0)
    groups = question_groups(ctx.questions)
    model = build_model(groups)

    centre_np, outer_np = centre_and_outer_ids()
    centre_ids = jnp.asarray(centre_np)
    outer_ids = jnp.asarray(outer_np)
    perms = jnp.asarray(pixel_permutations())
    base_key = jax.random.PRNGKey(0)

    def augment_and_keep(key, x, full):
        kd, kk = jax.random.split(key)
        b = x.shape[0]
        ks = jax.random.randint(kd, (b,), 0, N_VIEWS)
        idx = jnp.take(perms, ks, axis=0)
        xf = x.reshape(b, VIEW * VIEW, 3)
        xf = jax.vmap(lambda a, p: jnp.take(a, p, axis=0))(xf, idx)
        x = xf.reshape(b, VIEW, VIEW, 3)
        if full:
            keep = jnp.broadcast_to(jnp.arange(N_TOK, dtype=jnp.int32), (b, N_TOK))
        else:
            noise = jax.random.uniform(kk, (b, outer_ids.shape[0]))
            order = jnp.argsort(noise, axis=1)[:, :N_OUTER_KEEP]
            sel = jnp.take(outer_ids, order)
            keep = jnp.concatenate([jnp.broadcast_to(centre_ids, (b, centre_ids.shape[0])), sel], axis=1)
            keep = keep.astype(jnp.int32)
        return x, keep

    def masked_mse(y, pred):
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        return jnp.sum(diff ** 2) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)

    def make_step(full):
        def loss_fn(tv, ntv, x, keep, y):
            pred, ntv2 = model.stateless_call(tv, ntv, [x, keep], training=True)
            return masked_mse(y, pred.astype(jnp.float32)), ntv2

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

        def step(tv, ntv, m, v, t, lr, x, y):
            t1 = t + 1
            key = jax.random.fold_in(base_key, t1)
            xa, keep = augment_and_keep(key, x, full)
            (loss, ntv2), g = grad_fn(tv, ntv, xa, keep, y.astype(jnp.float32))
            tf = t1.astype(jnp.float32)
            c1 = 1.0 - BETA1 ** tf
            c2 = 1.0 - BETA2 ** tf
            new_tv, new_m, new_v = [], [], []
            for w, gi, mi, vi in zip(tv, g, m, v):
                gi = gi.astype(jnp.float32)
                mi = BETA1 * mi + (1.0 - BETA1) * gi
                vi = BETA2 * vi + (1.0 - BETA2) * gi * gi
                upd = (mi / c1) / (jnp.sqrt(vi / c2) + EPS)
                w = w - lr * upd - lr * WEIGHT_DECAY * w
                new_tv.append(w)
                new_m.append(mi)
                new_v.append(vi)
            return new_tv, ntv2, new_m, new_v, t1, loss

        return jax.jit(step, donate_argnums=(0, 1, 2, 3))

    state = {
        "tv": [jnp.array(v.value) for v in model.trainable_variables],
        "ntv": [jnp.array(v.value) for v in model.non_trainable_variables],
        "t": jnp.zeros((), jnp.int32),
        "prev": None,
    }
    state["m"] = [jnp.zeros_like(w) for w in state["tv"]]
    state["v"] = [jnp.zeros_like(w) for w in state["tv"]]
    steps = {}
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    def fit(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        full = bool(done >= FULL_FROM)
        if full not in steps:
            steps[full] = make_step(full)
        lr = np.float32(rate(done))
        s = state
        s["tv"], s["ntv"], s["m"], s["v"], s["t"], loss = steps[full](
            s["tv"], s["ntv"], s["m"], s["v"], s["t"], lr, x, y)
        if s["prev"] is not None:
            ctx.step(BATCH, float(s["prev"]))
        s["prev"] = loss

    stop = threading.Event()
    threads = []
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
            if len(rows) == BATCH:
                fit(x, targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            # --- copy the cache to the GPU in chunks, in place ---
            cache_dev = None
            try:
                buf = jnp.zeros((n, VIEW, VIEW, 3), jnp.uint8)

                def _put(b, chunk, lo):
                    z = lo * 0
                    return jax.lax.dynamic_update_slice(b, chunk, (lo, z, z, z))

                put = jax.jit(_put, donate_argnums=0)
                ch = min(UPLOAD_CHUNK, n)
                for lo in range(0, n, ch):
                    if ctx.time_left() < stop_before + 20:
                        raise RuntimeError("too little time to copy the cache")
                    lo = min(lo, n - ch)
                    buf = put(buf, np.ascontiguousarray(cache[lo:lo + ch]), np.int32(lo))
                buf.block_until_ready()
                cache_dev = buf
            except Exception:
                cache_dev = None
                buf = None

            if cache_dev is not None:
                y_dev = jax.device_put(targets)

                def _fetch(c, yd, i):
                    key = jax.random.fold_in(jax.random.PRNGKey(12345), i)
                    rows = jax.random.randint(key, (BATCH,), 0, n)
                    return jnp.take(c, rows, axis=0), jnp.take(yd, rows, axis=0)

                fetch = jax.jit(_fetch)
                i = 0
                while ctx.time_left() > stop_before:
                    x, y = fetch(cache_dev, y_dev, np.int32(i))
                    i += 1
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
                    t = threading.Thread(target=sampler, args=(1000 + s,), daemon=True)
                    t.start()
                    threads.append(t)
                while ctx.time_left() > stop_before:
                    try:
                        x, y = ready.get(timeout=1.0)
                    except queue.Empty:
                        continue
                    fit(x, y)
        if state["prev"] is not None:
            ctx.step(BATCH, float(state["prev"]))
            state["prev"] = None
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

    for var, val in zip(model.trainable_variables, state["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, state["ntv"]):
        var.assign(val)

    all_ids = np.broadcast_to(np.arange(N_TOK, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, N_TOK)).copy()

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.stack([np.ascontiguousarray(dihedral(v, k)) for k in range(N_VIEWS) for v in base])
        out = np.asarray(model.predict_on_batch([x, all_ids]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
