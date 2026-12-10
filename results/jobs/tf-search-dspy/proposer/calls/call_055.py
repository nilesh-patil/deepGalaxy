"""The token-dropping GPU-cache file with ONE change: how the answer is posed.

Its source was not shown, so this file rebuilds that base from its description (candidate 672b10e2a09a plus
token dropping). The base is:
  * first pass: 7 spawn workers decode every jpeg once. Each worker writes the central 128 px of
    img.reduce(2) (the central 256 px at half resolution, uint8) into a numpy memmap and returns it.
    Training runs on every full batch of 128 as it arrives.
  * after the pass: the pool is stopped. The cache is copied to the GPU chunk by chunk into a donated
    device buffer, and a jitted sampler draws random rows. If the GPU copy fails, 5 CPU threads
    sample from the memmap instead.
  * the random dihedral element per image is applied on the GPU inside the training step, with a
    precomputed (8, H*W) index gather.
  * model: uint8 input. A weightless shifted-patch-token layer (arXiv:2112.13492) makes the view plus
    4 copies shifted 8 px diagonally, 15 channels, on an 8x8 grid of 16 px patches, 3840 numbers each.
    A weightless one-hot token selection follows, then LayerNorm and ONE Dense patch projection to 192,
    then learned positions looked up at the kept ids. Then come 6 pre-norm blocks (3 heads, MLP 768),
    a final LayerNorm, and the mean over tokens. Mixed bfloat16.
  * token dropping: for the first 80% of the time, the 16 central tokens (rows and columns 2..5,
    invariant under the dihedral group) are kept, plus 16 of the 48 outer tokens chosen at random per
    image. After that, and at test, all 64 are kept.
  * hand-written AdamW (0.9/0.999, eps 1e-7, decoupled decay 0.05) on model.stateless_call, jitted
    with donated weights and moments. Warm-up to 5e-4 over 5% of the time, then a cosine to zero.
    8-view dihedral test-time mean.

What changes (CATEGORY target): the 30 outputs are no longer independent sigmoids. They are 30 logits, and
one softmax is taken per question (10 groups), so the predicted fractions of a question always sum to 1,
as the volunteer vote fractions do. Training is still masked MSE on the vote fractions of asked
questions. This posing gained about 0.0008 on the older shifted-patch base (0.1821 vs 0.1829). It adds no
per-image work, so it should carry over to the faster token-dropping base.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "token-dropping GPU-cache pipeline (rebuilt from its description) with the answer posed as one softmax per question trained by masked MSE, so fractions within a question sum to 1"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between the per-question softmax outputs and the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB uint8), random dihedral transform in training; shifted patch tokens (view plus 4 copies shifted 8 px diagonally) on an 8x8 grid of 16 px; 16 central + 16 random outer tokens kept for the first 80% of the time, all 64 after and at test; learned positions"
FORMULATION_OUTPUT = "30 answer logits read from the mean of the output tokens, one softmax per question (10 groups) so fractions sum to 1 within a question; masked MSE against the vote fractions of asked questions"
OUTPUT_RULE = "the per-question softmax values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOK = GRID * GRID
SHIFT = 8
SPT_CH = 15
PATCH_DIM = PATCH * PATCH * SPT_CH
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
SAMPLER_THREADS = 5
COPY_CHUNK = 4096

CENTRAL = [r * GRID + c for r in range(2, 6) for c in range(2, 6)]
OUTER = [i for i in range(N_TOK) if i not in CENTRAL]


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(v, k):
    """Element k (0..7) of the dihedral group applied to an (H, W, C) array."""
    v = np.rot90(v, k % 4, axes=(0, 1))
    if k >= 4:
        v = v[:, ::-1]
    return v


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


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


# --- loader processes (first pass only): decode, store into the shared cache file, return the views ---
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

    class ShiftedPatches(layers.Layer):
        """Weightless: uint8 view -> the view plus 4 diagonal 8 px shifts (zero padded) -> 64 flat patches."""

        def call(self, x):
            x = ops.cast(x, self.compute_dtype) * (1.0 / 255.0)
            p = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            parts = [x]
            for a, b in ((0, 0), (0, 2 * SHIFT), (2 * SHIFT, 0), (2 * SHIFT, 2 * SHIFT)):
                parts.append(p[:, a:a + VIEW, b:b + VIEW, :])
            x = ops.concatenate(parts, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, SPT_CH))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, N_TOK, PATCH_DIM))

    class SelectTokens(layers.Layer):
        """Weightless: keep the tokens listed in ids (one-hot gather)."""

        def call(self, patches, ids):
            oh = ops.cast(ops.one_hot(ids, N_TOK), patches.dtype)
            return ops.einsum("bkn,bnd->bkd", oh, patches)

    class AddPositions(layers.Layer):
        """One learned vector per grid position, looked up at the kept ids and added to the tokens."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_TOK, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, x, ids):
            oh = ops.cast(ops.one_hot(ids, N_TOK), x.dtype)
            return x + ops.einsum("bkn,nd->bkd", oh, ops.cast(self.table, x.dtype))

    class QuestionSoftmax(layers.Layer):
        """Weightless: one softmax over the answers of every question."""

        def __init__(self, question_spans, **kw):
            super().__init__(**kw)
            self.question_spans = [tuple(g) for g in question_spans]

        def call(self, z):
            z = ops.cast(z, "float32")
            return ops.concatenate([ops.softmax(z[:, lo:hi], axis=-1) for lo, hi in self.question_spans], axis=-1)

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = ShiftedPatches(name="shifted_patch_tokens")(image)
    x = SelectTokens(name="select_tokens")(x, keep)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)   # the one linear map of every flattened patch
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
    z = layers.Dense(30, dtype="float32", name="answer_logits")(x)
    out = QuestionSoftmax(groups, dtype="float32", name="question_softmax")(z)
    return keras.Model([image, keep], out, name="token_drop_encoder")


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    groups = question_groups(ctx.questions)
    assert groups[-1][1] == 30
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    keras.config.set_dtype_policy("mixed_bfloat16")
    model = build_model(groups)

    perms_np = np.stack([dihedral(np.arange(VIEW * VIEW).reshape(VIEW, VIEW, 1), k)[..., 0].reshape(-1)
                         for k in range(N_VIEWS)]).astype(np.int32)
    perms = jnp.asarray(perms_np)
    central = jnp.asarray(np.array(CENTRAL, np.int32))
    outer = jnp.asarray(np.array(OUTER, np.int32))
    base_key = jax.random.PRNGKey(1)
    sample_key = jax.random.PRNGKey(2)

    def loss_fn(tv, ntv, x, ids, y):
        pred, ntv2 = model.stateless_call(tv, ntv, [x, ids], training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv2

    def step_fn(tv, ntv, m, s, x, y, lr, t, drop):
        b = x.shape[0]
        key = jax.random.fold_in(base_key, t)
        k_aug, k_drop = jax.random.split(key)
        ks = jax.random.randint(k_aug, (b,), 0, N_VIEWS)
        xf = x.reshape(b, VIEW * VIEW, 3)
        xa = jax.vmap(lambda img, q: img[q])(xf, perms[ks]).reshape(b, VIEW, VIEW, 3)
        if drop:
            noise = jax.random.uniform(k_drop, (b, len(OUTER)))
            pick = jnp.argsort(noise, axis=1)[:, :KEEP_OUTER]
            ids = jnp.concatenate([jnp.broadcast_to(central, (b, len(CENTRAL))), outer[pick]], axis=1)
        else:
            ids = jnp.broadcast_to(jnp.arange(N_TOK, dtype=jnp.int32), (b, N_TOK))
        ids = ids.astype(jnp.int32)
        (loss, ntv2), grads = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, xa, ids, y)
        tt = t.astype(jnp.float32)
        bc1 = 1.0 - 0.9 ** tt
        bc2 = 1.0 - 0.999 ** tt
        new_tv, new_m, new_s = [], [], []
        for w, g, mi, si in zip(tv, grads, m, s):
            g = g.astype(jnp.float32)
            mi = 0.9 * mi + 0.1 * g
            si = 0.999 * si + 0.001 * g * g
            upd = (mi / bc1) / (jnp.sqrt(si / bc2) + 1e-7)
            w = w - lr * WEIGHT_DECAY * w - lr * upd
            new_tv.append(w)
            new_m.append(mi)
            new_s.append(si)
        return new_tv, ntv2, new_m, new_s, loss

    train_step = jax.jit(step_fn, donate_argnums=(0, 1, 2, 3), static_argnames=("drop",))

    def sample_fn(c, tg, t):
        rows = jax.random.randint(jax.random.fold_in(sample_key, t), (BATCH,), 0, n)
        return jnp.take(c, rows, axis=0), jnp.take(tg, rows, axis=0)

    sample = jax.jit(sample_fn)

    state = {
        "tv": [v.value for v in model.trainable_variables],
        "ntv": [v.value for v in model.non_trainable_variables],
        "t": 0,
        "prev": None,
    }
    state["m"] = [jnp.zeros_like(w) for w in state["tv"]]
    state["s"] = [jnp.zeros_like(w) for w in state["tv"]]
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    def fit(x, y):
        state["t"] += 1
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        tv, ntv, m, s, loss = train_step(state["tv"], state["ntv"], state["m"], state["s"], x, y,
                                         np.float32(rate(done)), np.int32(state["t"]),
                                         drop=bool(done < FULL_FROM))
        state["tv"], state["ntv"], state["m"], state["s"] = tv, ntv, m, s
        if state["prev"] is not None:
            ctx.step(BATCH, float(state["prev"]))
        state["prev"] = loss

    stop = threading.Event()
    threads = []
    dev_cache = None
    dev_targets = None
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
            if len(rows) == BATCH:   # the short remainder is only cached, so one input shape is compiled
                fit(x, targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            # --- copy the cache to the GPU in chunks into one donated buffer ---
            use_gpu = False
            try:
                n_pad = -(-n // COPY_CHUNK) * COPY_CHUNK
                put = jax.jit(lambda c, chunk, lo: jax.lax.dynamic_update_slice(c, chunk, (lo, 0, 0, 0)),
                              donate_argnums=0)
                dev_cache = jnp.zeros((n_pad, VIEW, VIEW, 3), jnp.uint8)
                for lo in range(0, n, COPY_CHUNK):
                    chunk = np.asarray(cache[lo:lo + COPY_CHUNK])
                    if len(chunk) < COPY_CHUNK:
                        chunk = np.concatenate([chunk, np.zeros((COPY_CHUNK - len(chunk), VIEW, VIEW, 3), np.uint8)])
                    dev_cache = put(dev_cache, chunk, np.int32(lo))
                dev_targets = jnp.asarray(targets)
                dev_cache.block_until_ready()
                use_gpu = True
            except Exception:
                dev_cache = None
                dev_targets = None
                use_gpu = False

            if use_gpu:
                while ctx.time_left() > stop_before:
                    x, y = sample(dev_cache, dev_targets, np.int32(state["t"]))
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

                for k in range(SAMPLER_THREADS):
                    th = threading.Thread(target=sampler, args=(1000 + k,), daemon=True)
                    th.start()
                    threads.append(th)
                while ctx.time_left() > stop_before:
                    try:
                        x, y = ready.get(timeout=1.0)
                    except queue.Empty:
                        continue
                    fit(x, y)
    finally:
        stop.set()
        for th in threads:
            th.join(timeout=5)
        pool.terminate()
        dev_cache = None
        dev_targets = None
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    if state["prev"] is not None:
        ctx.step(BATCH, float(state["prev"]))
    for var, val in zip(model.trainable_variables, state["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, state["ntv"]):
        var.assign(val)

    ids_pred = np.tile(np.arange(N_TOK, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, 1))
    blank = np.zeros((VIEW, VIEW, 3), np.uint8)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.uint8)
        out = np.asarray(model.predict_on_batch([x, ids_pred]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
