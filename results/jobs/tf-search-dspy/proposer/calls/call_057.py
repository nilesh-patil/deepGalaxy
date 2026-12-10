"""The token-dropping GPU-cache file, rebuilt from its description, with ONE change: how the answer is posed.

The source of the base was not shown, so it is rebuilt here from the description given:
  * First pass: 7 spawn workers decode every image once. The view is the central 128 px of img.reduce(2),
    i.e. the central 256 px at half resolution, uint8. Each view is written into a numpy memmap, and training
    runs on every full batch of 128 as it arrives. The short remainder is only cached.
  * After the pass: the cache is copied to the GPU in fixed-size chunks, along with the targets. A jitted
    sample() draws random rows. The random dihedral element per image is applied inside the training step as
    a precomputed (8, H*W) permutation gather. If the GPU copy fails, CPU sampler threads read the memmap.
  * Model: uint8 view -> Rescaling(1/255) -> weightless shifted patch tokens (the view plus 4 copies
    shifted 8 px diagonally, zero padded, 15 channels, 8x8 grid of 16 px patches, 3840 numbers each)
    -> weightless token selection (one-hot einsum) -> LayerNorm -> Dense(192), the one patch projection
    -> learned positions looked up at the kept ids -> 6 pre-norm blocks (3 heads, MLP 768) -> LayerNorm
    -> mean over tokens -> Dense(30, float32). Mixed bfloat16.
  * Token dropping: for the first 80% of the time, keep the 16 central tokens (rows and columns 2..5) plus
    16 of the 48 outer tokens, picked at random per image. After that, and at test, keep all 64.
  * Training step written by hand: value_and_grad over stateless_call, AdamW (0.9 / 0.999, eps 1e-7,
    decoupled weight decay 0.05), and a learning rate that warms up to 5e-4 over 5% of the time, then follows a
    cosine to zero. Batch 128. The loss of a step is reported after the next one has been queued.
  * Test: mean over the 8 dihedral views, clipped to 0..1.

What changes (the answer): the 30 outputs are no longer independent sigmoids. They are 10 groups of logits,
one softmax per question, so the fractions of every question sum to 1 by construction. The output bias starts
at the log of the mean training fraction of each answer, so the network starts at the mean predictor. The
loss is still the masked MSE against the vote fractions of asked questions. On the older pipeline this
posing gave 0.1821 against 0.1829; here it is tested on the faster token-dropping pipeline.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "token-dropping GPU-cache file (rebuilt from its description) with the answer posed as one softmax per question trained by masked MSE, output bias at the log mean fractions"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between the per-question softmax fractions and the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px uint8 RGB), random dihedral transform in training; view plus 4 copies shifted 8 px diagonally cut into 64 shifted patch tokens of 16x16x15, LayerNorm, linear embedding, learned positions; first 80% of the time only 16 central plus 16 random outer tokens kept"
FORMULATION_OUTPUT = "30 logits read from the mean of the kept output tokens, one softmax per question (10 groups, bias started at log mean fractions); masked MSE of the softmax fractions against the vote fractions of asked questions"
OUTPUT_RULE = "the per-question softmax fractions (each question sums to 1) with all 64 tokens kept, averaged over the 8 dihedral views of the image, clipped to 0..1"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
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
B1 = 0.9
B2 = 0.999
EPS = 1e-7
DROP_UNTIL = 0.8
N_OUTER_KEEP = 16
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 5
PUT_CHUNK = 4096

CENTRE_IDS = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER_IDS = np.array([i for i in range(N_TOKENS) if i not in set(CENTRE_IDS.tolist())], np.int32)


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
    return tuple(groups)


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def build_model(groups):
    import keras
    from keras import layers, ops

    class ShiftedPatches(layers.Layer):
        """Weightless: the view and 4 diagonally shifted copies, cut into 64 flattened 16x16x15 patches."""

        def call(self, x):
            p = ops.pad(x, ((0, 0), (SHIFT, SHIFT), (SHIFT, SHIFT), (0, 0)))
            views = [x]
            for dy, dx in ((-SHIFT, -SHIFT), (-SHIFT, SHIFT), (SHIFT, -SHIFT), (SHIFT, SHIFT)):
                views.append(p[:, SHIFT + dy:SHIFT + dy + VIEW, SHIFT + dx:SHIFT + dx + VIEW, :])
            s = ops.concatenate(views, axis=-1)
            s = ops.reshape(s, (-1, GRID, PATCH, GRID, PATCH, CHANNELS))
            s = ops.transpose(s, (0, 1, 3, 2, 4, 5))
            return ops.reshape(s, (-1, N_TOKENS, PATCH_DIM))

        def compute_output_shape(self, s):
            return (s[0], N_TOKENS, PATCH_DIM)

    class SelectTokens(layers.Layer):
        """Weightless: keep the tokens listed in ids (one-hot einsum)."""

        def call(self, inputs):
            tokens, ids = inputs
            oh = ops.one_hot(ids, N_TOKENS, dtype=self.compute_dtype)
            return ops.einsum("bkn,bnd->bkd", oh, ops.cast(tokens, self.compute_dtype))

        def compute_output_shape(self, shapes):
            t, i = shapes
            return (t[0], i[1], t[2])

    class AddPositions(layers.Layer):
        """One learned vector per grid position, looked up at the kept ids."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_TOKENS, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            x, ids = inputs
            oh = ops.one_hot(ids, N_TOKENS, dtype=self.compute_dtype)
            pos = ops.einsum("bkn,nd->bkd", oh, ops.cast(self.table, self.compute_dtype))
            return ops.cast(x, self.compute_dtype) + pos

        def compute_output_shape(self, shapes):
            return shapes[0]

    class QuestionSoftmax(layers.Layer):
        """Weightless: one softmax per question over its answers."""

        def __init__(self, groups, **kw):
            super().__init__(**kw)
            self.groups = tuple(groups)

        def call(self, z):
            return ops.concatenate([ops.softmax(z[:, lo:hi], axis=-1) for lo, hi in self.groups], axis=-1)

        def compute_output_shape(self, s):
            return s

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patch_tokens")(x)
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
    z = layers.Dense(30, dtype="float32", name="answer_logits")(x)
    out = QuestionSoftmax(groups, dtype="float32", name="question_softmax")(z)
    return keras.Model([image, keep], out, name="token_drop_encoder")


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

    groups = question_groups(ctx.questions)
    model = build_model(groups)
    means = np.clip(np.asarray(ctx.answer_means, dtype=np.float32), 1e-3, None)
    model.get_layer("answer_logits").bias.assign(np.log(means).astype(np.float32))

    stop_before = 15 if ctx.train_seconds >= 300 else 5

    idx = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW, 1)
    perms = jnp.asarray(np.stack([dihedral(idx, k)[..., 0].reshape(-1) for k in range(N_VIEWS)]).astype(np.int32))
    centre = jnp.asarray(CENTRE_IDS)
    outer = jnp.asarray(OUTER_IDS)

    def loss_fn(tv, ntv, x, ids, y):
        pred, ntv = model.stateless_call(tv, ntv, [x, ids], training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def make_step(n_outer):
        def step(tv, ntv, m, v, t, lr, x, y, i):
            key = jax.random.fold_in(jax.random.PRNGKey(7), i)
            ka, kt = jax.random.split(key)
            ks = jax.random.randint(ka, (BATCH,), 0, N_VIEWS)
            flat = x.reshape(BATCH, VIEW * VIEW, 3)
            x = jax.vmap(lambda a, p: jnp.take(a, p, axis=0))(flat, perms[ks]).reshape(BATCH, VIEW, VIEW, 3)
            if n_outer >= len(OUTER_IDS):
                ids = jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32), (BATCH, N_TOKENS))
            else:
                pick = jnp.argsort(jax.random.uniform(kt, (BATCH, len(OUTER_IDS))), axis=1)[:, :n_outer]
                ids = jnp.concatenate([jnp.broadcast_to(centre, (BATCH, len(CENTRE_IDS))), outer[pick]], axis=1)
            (loss, ntv), g = grad_fn(tv, ntv, x, ids, y)
            t = t + 1.0
            lr = jnp.asarray(lr, jnp.float32)
            m = [B1 * mi + (1.0 - B1) * gi for mi, gi in zip(m, g)]
            v = [B2 * vi + (1.0 - B2) * gi * gi for vi, gi in zip(v, g)]
            bc1 = 1.0 - jnp.power(B1, t)
            bc2 = 1.0 - jnp.power(B2, t)
            tv = [w - lr * ((mi / bc1) / (jnp.sqrt(vi / bc2) + EPS) + WEIGHT_DECAY * w)
                  for w, mi, vi in zip(tv, m, v)]
            return tv, ntv, m, v, t, loss

        return jax.jit(step, donate_argnums=(0, 1, 2, 3, 4))

    step_drop = make_step(N_OUTER_KEEP)
    step_full = make_step(len(OUTER_IDS))

    tv0 = [jnp.array(w.value) for w in model.trainable_variables]
    ntv0 = [jnp.array(w.value) for w in model.non_trainable_variables]
    state = [tv0, ntv0, [jnp.zeros_like(w) for w in tv0], [jnp.zeros_like(w) for w in tv0], jnp.zeros((), jnp.float32)]
    counter = [0]
    pending_loss = [None]

    def fit(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        fn = step_drop if done < DROP_UNTIL else step_full
        tv, ntv, m, v, t = state
        tv, ntv, m, v, t, loss = fn(tv, ntv, m, v, t, float(rate(done)), x, y, counter[0])
        state[:] = [tv, ntv, m, v, t]
        counter[0] += 1
        if pending_loss[0] is not None:
            ctx.step(BATCH, float(pending_loss[0]))
        pending_loss[0] = loss

    stop = threading.Event()
    threads = []
    dev_cache = None
    try:
        # first pass: decode every image once, fill the cache, train on full batches as they arrive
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
                fit(jax.device_put(x), jax.device_put(targets[rows]))
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            # copy the cache to the GPU in fixed-size chunks (one compile of the update)
            try:
                put = jax.jit(lambda buf, chunk, lo: jax.lax.dynamic_update_slice(buf, chunk, (lo, 0, 0, 0)),
                              donate_argnums=0)
                n_pad = -(-n // PUT_CHUNK) * PUT_CHUNK
                buf = jnp.zeros((n_pad, VIEW, VIEW, 3), jnp.uint8)
                for lo in range(0, n, PUT_CHUNK):
                    hi = min(n, lo + PUT_CHUNK)
                    block = np.array(cache[lo:hi])
                    if hi - lo < PUT_CHUNK:
                        block = np.concatenate([block, np.zeros((PUT_CHUNK - (hi - lo), VIEW, VIEW, 3), np.uint8)])
                    buf = put(buf, jax.device_put(block), lo)
                buf.block_until_ready()
                dev_cache = buf
                dev_targets = jax.device_put(targets)
            except Exception:
                dev_cache = None
                buf = None

            if dev_cache is not None:
                def sample_fn(cache_dev, targets_dev, i):
                    key = jax.random.fold_in(jax.random.PRNGKey(11), i)
                    rows = jax.random.randint(key, (BATCH,), 0, n)
                    return jnp.take(cache_dev, rows, axis=0), jnp.take(targets_dev, rows, axis=0)

                sample = jax.jit(sample_fn)
                while ctx.time_left() > stop_before:
                    x, y = sample(dev_cache, dev_targets, counter[0])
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
                    fit(jax.device_put(x), jax.device_put(y))
        if pending_loss[0] is not None:
            ctx.step(BATCH, float(pending_loss[0]))
            pending_loss[0] = None
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
        pool.terminate()
        dev_cache = None
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    tv_final, ntv_final = list(state[0]), list(state[1])
    for var, val in zip(model.trainable_variables, tv_final):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, ntv_final):
        var.assign(val)

    infer = jax.jit(lambda tv, ntv, x, ids: model.stateless_call(tv, ntv, [x, ids], training=False)[0])
    full_ids = jnp.asarray(np.tile(np.arange(N_TOKENS, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, 1)))
    blank = np.zeros((VIEW, VIEW, 3), np.uint8)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.uint8)
        out = np.asarray(infer(tv_final, ntv_final, x, full_ids), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
