"""The token-dropping file (the best at 300 s), with ONE change: how the answer is posed.

The source of that file was not shown, so this file rebuilds it from its description. The description is
of pipeline 672b10e2a09a plus token dropping:
  * First pass: 7 spawn loader processes decode every jpeg once. Each takes the central 128 px of the 2x2
    block average and writes it into a uint8 memmap cache. Training runs on every full batch of 128 as it
    arrives.
  * After the pass: the cache (about 8.4 GB) and the targets are put on the GPU. A jitted sampler draws
    random rows and applies a random dihedral element per image through a precomputed (8, H*W) index
    gather. If the GPU copy fails, CPU sampler threads feed a queue instead.
  * Model: uint8 input. A weightless ShiftedPatches layer makes the view plus 4 copies shifted 8 px
    diagonally (15 channels) and cuts it into an 8x8 grid of 16 px patches. A weightless SelectTokens layer
    keeps some of them. Then LayerNorm, ONE Dense patch projection to 192, learned positions looked up at
    the kept ids, 6 pre-norm blocks (MHA 3 heads, MLP 768), LayerNorm, the mean over the tokens and
    Dense(30).
  * Precision and optimiser: mixed bfloat16. A hand-written AdamW step (0.9 / 0.999, eps 1e-7, decoupled
    weight decay 0.05) is jitted over stateless_call with donated weights and moments.
  * Schedule: warm-up to 5e-4 over 5% of the time, then a cosine to zero. The loss of a step is read
    after the next step has been queued.
  * Token dropping: for the first 80% of the time, keep the 16 central tokens plus 16 of the 48 outer
    tokens, chosen at random per image. After that, and at test, keep all 64.

What changes against that file: the answer. The 30 sigmoids become 30 logits with one softmax per question
over its answers (10 groups), so the predicted fractions of a question sum to 1, as the targets do. The
training loss is still the masked MSE between those fractions and the vote fractions of the asked
questions, so the score's metric is optimised directly. In 1200 s runs this posing gave 0.1821 against
0.1829 on the shifted-patch file. Here it is tested on the faster token-dropping pipeline. It adds no
CPU or GPU work per image and no extra compilation.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading

from collections import deque

import numpy as np

IDEA = "token-dropping GPU-cache file (rebuilt from its description) with the answer posed as one softmax per question over its answers, trained by masked MSE on the vote fractions"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between the per-question softmax fractions and the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px uint8), random dihedral transform; view plus 4 copies shifted 8 px diagonally, 8x8 grid of 16 px patches (3840 numbers), LayerNorm, one linear projection, learned positions; first 80% of time keep 16 central + 16 random outer tokens, then all 64"
FORMULATION_OUTPUT = "30 logits from the mean of the output tokens, one softmax per question over its answers (10 groups); masked MSE between those fractions and the vote fractions of asked questions"
OUTPUT_RULE = "the per-question softmax fractions with all 64 tokens kept, averaged over the 8 dihedral views of the image, are the 30 vote fractions; they sum to 1 within each question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_PATCHES = GRID * GRID
SHIFT = 8
N_CHANNELS = 15
PATCH_DIM = PATCH * PATCH * N_CHANNELS
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
FULL_FROM = 0.8
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-7
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 5
OUTER_KEEP = 16

CENTRAL = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER = np.array([i for i in range(N_PATCHES) if i not in set(CENTRAL.tolist())], np.int32)


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(v, k):
    """Element k (0..7) of the dihedral group applied to the first two axes."""
    v = np.rot90(v, k % 4, axes=(0, 1))
    if k >= 4:
        v = v[:, ::-1]
    return v


def dihedral_perms():
    """(8, H*W) int32: flat source pixel of every output pixel, for each dihedral element."""
    idx = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW)
    return np.stack([np.ascontiguousarray(dihedral(idx, k)).ravel() for k in range(N_VIEWS)]).astype(np.int32)


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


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
        """Weightless: the view plus 4 copies shifted 8 px diagonally, cut into 64 flattened 16 px patches."""

        def call(self, image):
            x = ops.cast(image, self.compute_dtype) / 255.0
            xp = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            views = [x]
            for dy, dx in ((-SHIFT, -SHIFT), (-SHIFT, SHIFT), (SHIFT, -SHIFT), (SHIFT, SHIFT)):
                views.append(xp[:, SHIFT + dy:SHIFT + dy + VIEW, SHIFT + dx:SHIFT + dx + VIEW, :])
            x = ops.concatenate(views, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, N_CHANNELS))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, N_PATCHES, PATCH_DIM))

        def compute_output_shape(self, shape):
            return (shape[0], N_PATCHES, PATCH_DIM)

    class SelectTokens(layers.Layer):
        """Weightless: keep the tokens whose ids are given (one-hot selection)."""

        def call(self, inputs):
            tokens, keep = inputs
            sel = ops.one_hot(keep, N_PATCHES, dtype=tokens.dtype)
            return ops.einsum("bkn,bnd->bkd", sel, tokens)

        def compute_output_shape(self, shapes):
            tokens, keep = shapes
            return (tokens[0], keep[1], tokens[2])

    class AddPositions(layers.Layer):
        """One learned vector per grid position, looked up at the kept ids and added to the tokens."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_PATCHES, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            x, keep = inputs
            return x + ops.cast(ops.take(self.table, keep, axis=0), x.dtype)

        def compute_output_shape(self, shapes):
            return shapes[0]

    class MeanTokens(layers.Layer):
        """Weightless: the mean over the output tokens."""

        def call(self, x):
            return ops.mean(x, axis=1)

        def compute_output_shape(self, shape):
            return (shape[0], shape[2])

    class GroupSoftmax(layers.Layer):
        """Weightless: one softmax per question over its answers."""

        def __init__(self, groups, **kwargs):
            super().__init__(**kwargs)
            self.groups = [tuple(g) for g in groups]

        def call(self, z):
            z = ops.cast(z, "float32")
            return ops.concatenate([ops.softmax(z[:, lo:hi], axis=-1) for lo, hi in self.groups], axis=-1)

        def compute_output_shape(self, shape):
            return shape

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = ShiftedPatches(name="shifted_patches")(image)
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
    x = MeanTokens(dtype="float32", name="mean_tokens")(x)
    z = layers.Dense(30, dtype="float32", name="answers")(x)
    out = GroupSoftmax(groups, dtype="float32", name="question_softmax")(z)
    return keras.Model([image, keep], out, name="dropping_encoder")


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.config.set_dtype_policy("mixed_bfloat16")
    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    import jax
    import jax.numpy as jnp

    groups = question_groups(ctx.questions)
    model = build_model(groups)
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    # --- hand-written AdamW step over stateless_call ---
    def loss_fn(tv, ntv, x, keep, y):
        pred, ntv = model.stateless_call(tv, ntv, [x, keep], training=True)
        pred = jnp.asarray(pred, jnp.float32)
        mask = jnp.isfinite(y)
        d = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        return jnp.sum(d * d) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0), ntv

    def step_fn(tv, ntv, m, v, t, lr, x, keep, y):
        (loss, ntv), g = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, x, keep, y)
        t = t + 1.0
        c1 = 1.0 - BETA1 ** t
        c2 = 1.0 - BETA2 ** t
        m = [BETA1 * a + (1.0 - BETA1) * b for a, b in zip(m, g)]
        v = [BETA2 * a + (1.0 - BETA2) * b * b for a, b in zip(v, g)]
        tv = [w - lr * ((a / c1) / (jnp.sqrt(b / c2) + EPS) + WEIGHT_DECAY * w) for w, a, b in zip(tv, m, v)]
        return tv, ntv, m, v, t, loss

    train_step = jax.jit(step_fn, donate_argnums=(0, 1, 2, 3))

    S = {"tv": [jnp.array(w.value) for w in model.trainable_variables],
         "ntv": [jnp.array(w.value) for w in model.non_trainable_variables]}
    S["m"] = [jnp.zeros_like(w) for w in S["tv"]]
    S["v"] = [jnp.zeros_like(w) for w in S["tv"]]
    S["t"] = jnp.zeros((), jnp.float32)

    # --- GPU-side augmentation and token choice ---
    perms = jnp.asarray(dihedral_perms())
    central = jnp.asarray(CENTRAL)
    outer = jnp.asarray(OUTER)
    full_keep = jnp.broadcast_to(jnp.arange(N_PATCHES, dtype=jnp.int32), (BATCH, N_PATCHES))
    aug_key = jax.random.PRNGKey(1)
    row_key = jax.random.PRNGKey(2)

    def aug_keep(x, i, full):
        k1, k2 = jax.random.split(jax.random.fold_in(aug_key, i))
        ks = jax.random.randint(k1, (BATCH,), 0, N_VIEWS)
        flat = x.reshape(BATCH, VIEW * VIEW, 3)
        x = jax.vmap(lambda f, p: f[p])(flat, perms[ks]).reshape(BATCH, VIEW, VIEW, 3)
        if full:
            keep = full_keep
        else:
            order = jnp.argsort(jax.random.uniform(k2, (BATCH, len(OUTER))), axis=1)[:, :OUTER_KEEP]
            keep = jnp.concatenate([jnp.broadcast_to(central, (BATCH, len(CENTRAL))), outer[order]], axis=1)
        return x, keep.astype(jnp.int32)

    prepare = jax.jit(aug_keep, static_argnums=(2,))

    def sample_fn(cache_dev, tgt_dev, i, full):
        rows = jax.random.randint(jax.random.fold_in(row_key, i), (BATCH,), 0, n)
        x, keep = aug_keep(jnp.take(cache_dev, rows, axis=0), i, full)
        return x, keep, jnp.take(tgt_dev, rows, axis=0)

    sample = jax.jit(sample_fn, static_argnums=(3,))

    count = [0]
    last = [None]

    def full_now():
        return 1.0 - ctx.time_left() / ctx.train_seconds >= FULL_FROM

    def fit(x, keep, y):
        lr = np.float32(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        S["tv"], S["ntv"], S["m"], S["v"], S["t"], loss = train_step(
            S["tv"], S["ntv"], S["m"], S["v"], S["t"], lr, x, keep, y)
        if last[0] is not None:
            ctx.step(BATCH, float(last[0]))
        last[0] = loss
        count[0] += 1

    stop = threading.Event()
    threads = []
    cache_dev = None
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
                xd, kd = prepare(x, np.int32(count[0]), full_now())
                fit(xd, kd, targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            try:
                cache_dev = jax.device_put(np.asarray(cache))
                cache_dev.block_until_ready()
                tgt_dev = jax.device_put(targets)
            except Exception:
                cache_dev = None
            if cache_dev is not None:
                # --- random batches drawn and augmented on the GPU ---
                while ctx.time_left() > stop_before:
                    x, keep, y = sample(cache_dev, tgt_dev, np.int32(count[0]), full_now())
                    fit(x, keep, y)
            else:
                # --- fallback: random batches read from the cache by threads ---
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
                    xd, kd = prepare(x, np.int32(count[0]), full_now())
                    fit(xd, kd, y)
        if last[0] is not None:
            ctx.step(BATCH, float(last[0]))
            last[0] = None
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
        pool.terminate()
        cache_dev = None
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    for var, val in zip(model.trainable_variables, S["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, S["ntv"]):
        var.assign(val)

    keep_all = np.tile(np.arange(N_PATCHES, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, 1))
    blank = np.zeros((VIEW, VIEW, 3), np.uint8)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.uint8)
        out = np.asarray(model.predict_on_batch([x, keep_all]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
