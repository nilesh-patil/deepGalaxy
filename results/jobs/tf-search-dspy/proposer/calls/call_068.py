"""A rebuild, from its written description (its source was not shown), of the token-dropping file on the
GPU-cache pipeline 672b10e2a09a, with ONE change: how the answer is posed.

Rebuilt pipeline (unchanged in intent):
  * first pass: 7 spawn workers decode every image once; the view is the central 128 px of img.reduce(2)
    (the central 256 px at half resolution), uint8, written into a numpy memmap and returned. Each full
    batch of 128 is trained on as it arrives (random dihedral element per image on the CPU, cheap uint8
    array ops only). The remainder batch is only cached.
  * after the pass: the cache is copied to the GPU in fixed-size blocks (one jitted, donated
    dynamic_update_slice, so the GPU never holds two copies). A jitted sampler draws random rows, applies a
    random dihedral element per image as a precomputed (8, H*W) index gather, and draws the kept tokens.
    If the GPU copy fails, 5 CPU sampler threads feed a queue from the memmap instead.
  * model: uint8 input -> Rescaling -> weightless shifted patch tokens (the view plus 4 copies shifted 8 px
    along the diagonals, zero filled, 15 channels, 8x8 grid of 16 px patches, 3840 numbers each) -> weightless
    token selection (one-hot einsum on the kept ids) -> LayerNorm -> Dense(192), the one patch projection ->
    learned positions looked up at the kept ids -> 6 pre-norm blocks (MHA 3 heads, MLP 768 gelu) ->
    LayerNorm -> mean over tokens -> answer layer. mixed_bfloat16, answer layer and loss in float32.
  * token dropping: for the first 80% of the time each image keeps the 16 central tokens (rows and columns
    2..5, invariant under the dihedral group) plus 16 of the 48 outer tokens chosen at random; from 80% on
    and at test all 64 are kept (a second compile).
  * a hand-written AdamW step (beta 0.9/0.999, eps 1e-7, decoupled weight decay 0.05) over
    model.stateless_call, jitted with the weights and moments donated; batch 128; learning rate warm-up to
    5e-4 over 5% of the time, then cosine to 0; the loss of a step is read after the next step is queued.
  * at the end the trained values are assigned back into the keras.Model; prediction averages the 8
    dihedral views of 64 padded images.

What changes (CATEGORY target): the token-dropping file reads 30 independent sigmoids. Here the same 30
outputs are logits, and a weightless layer applies one softmax per question over that question's answers
(10 groups: 3,2,2,2,4,2,3,3,3,6). So the fractions of every question sum to one by construction, and the
network does not spend steps learning that constraint. The loss is still the masked MSE on the vote
fractions, which matches the scored RMSE. On the older pipeline this posing gave 0.1821 against 0.1829.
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
LOSS = "mean squared error between per-question softmax fractions and the vote fractions of asked questions (unasked cells masked)"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB), random dihedral transform, plus 4 copies shifted 8 px diagonally (15 channels), 8x8 grid of 16 px patches, layer norm + one linear map, learned positions; first 80% of the time 16 centre + 16 random outer tokens kept, then all 64"
FORMULATION_OUTPUT = "30 logits from the mean of the output tokens, one softmax per question over its answers (10 groups), masked MSE between those fractions and the vote fractions of asked questions"
OUTPUT_RULE = "with all 64 tokens kept, the per-question softmax probabilities (in the 30-answer order) averaged over the 8 dihedral views (4 rotations x flip) are the 30 vote fractions"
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
WARMUP = 0.05
FULL_FROM = 0.8
N_OUTER_KEEP = 16
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 5
CHUNK = 4096

CENTRE_IDS = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER_IDS = np.array([i for i in range(N_TOKENS) if i not in set(CENTRE_IDS.tolist())], np.int32)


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


def np_keep(rng, b):
    """Kept token ids (b, 32): the 16 central tokens plus 16 random outer ones per image."""
    pick = np.argsort(rng.random((b, len(OUTER_IDS))), axis=1)[:, :N_OUTER_KEEP]
    centre = np.broadcast_to(CENTRE_IDS, (b, len(CENTRE_IDS)))
    return np.ascontiguousarray(np.concatenate([centre, OUTER_IDS[pick]], axis=1).astype(np.int32))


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


def build_model(sizes):
    import keras
    from keras import layers, ops

    n_q = len(sizes)
    max_a = max(sizes)
    n_out = int(sum(sizes))
    pad_index = np.full((n_q * max_a,), n_out, np.int32)
    out_index = []
    off = 0
    for q, s in enumerate(sizes):
        pad_index[q * max_a:q * max_a + s] = off + np.arange(s)
        out_index.extend(q * max_a + a for a in range(s))
        off += s
    out_index = np.array(out_index, np.int32)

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

        def compute_output_shape(self, shape):
            return (shape[0], N_TOKENS, PATCH_DIM)

    class SelectTokens(layers.Layer):
        """Keep the tokens whose ids are given (one-hot einsum). No weights."""

        def call(self, inputs):
            x, ids = inputs
            oh = ops.one_hot(ids, N_TOKENS, dtype=self.compute_dtype)
            return ops.einsum("bkn,bnd->bkd", oh, ops.cast(x, self.compute_dtype))

        def compute_output_shape(self, shapes):
            return (shapes[0][0], shapes[1][1], shapes[0][2])

    class AddPositions(layers.Layer):
        """A learned (64, width) table, looked up at the kept ids and added to the tokens."""

        def build(self, shapes):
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
        """30 logits -> one softmax per question over its answers -> 30 fractions in the same order."""

        def call(self, logits):
            ext = ops.concatenate([logits, ops.full_like(logits[:, :1], -1e9)], axis=1)
            padded = ops.reshape(ops.take(ext, pad_index, axis=1), (-1, n_q, max_a))
            p = ops.softmax(padded, axis=-1)
            return ops.take(ops.reshape(p, (-1, n_q * max_a)), out_index, axis=1)

        def compute_output_shape(self, shape):
            return shape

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
    logits = layers.Dense(n_out, dtype="float32", name="answer_logits")(x)
    out = QuestionSoftmax(dtype="float32", name="answers")(logits)
    return keras.Model([image, keep], out, name="question_softmax_encoder")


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
    sizes = [len(a) for a in ctx.questions.values()]
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_model(sizes)
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    def loss_fn(tv, ntv, x, keep, y):
        pred, ntv2 = model.stateless_call(tv, ntv, [x, keep], training=True)
        return masked_mse(y, pred), ntv2

    @partial(jax.jit, donate_argnums=(0, 1, 2, 3))
    def train_step(tv, ntv, m, v, x, keep, y, lr, t):
        (loss, ntv2), grads = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, x, keep, y)
        c1 = 1.0 - 0.9 ** t
        c2 = 1.0 - 0.999 ** t
        new_p, new_m, new_v = [], [], []
        for p, g, mi, vi in zip(tv, grads, m, v):
            g = g.astype(jnp.float32)
            mi = 0.9 * mi + 0.1 * g
            vi = 0.999 * vi + 0.001 * g * g
            p = p - lr * WEIGHT_DECAY * p - lr * (mi / c1) / (jnp.sqrt(vi / c2) + 1e-7)
            new_p.append(p)
            new_m.append(mi)
            new_v.append(vi)
        return new_p, ntv2, new_m, new_v, loss

    tv0 = [jnp.array(v.value) for v in model.trainable_variables]
    state = {
        "tv": tv0,
        "ntv": [jnp.array(v.value) for v in model.non_trainable_variables],
        "m": [jnp.zeros_like(p) for p in tv0],
        "v": [jnp.zeros_like(p) for p in tv0],
        "t": 0,
        "prev": None,
    }

    def progress():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    def fit(x, keep, y, lr):
        state["t"] += 1
        out = train_step(state["tv"], state["ntv"], state["m"], state["v"], x, keep, y,
                         np.float32(lr), np.float32(state["t"]))
        state["tv"], state["ntv"], state["m"], state["v"], loss = out
        if state["prev"] is not None:
            ctx.step(BATCH, float(state["prev"]))
        state["prev"] = loss

    full_keep_np = np.ascontiguousarray(np.tile(np.arange(N_TOKENS, dtype=np.int32), (BATCH, 1)))

    def copy_to_device():
        n_pad = -(-n // CHUNK) * CHUNK

        @partial(jax.jit, donate_argnums=0)
        def put(c, block, start):
            z = jnp.zeros((), start.dtype)
            return jax.lax.dynamic_update_slice(c, block, (start, z, z, z))

        g = jnp.zeros((n_pad, VIEW, VIEW, 3), jnp.uint8)
        for lo in range(0, n, CHUNK):
            hi = min(n, lo + CHUNK)
            block = np.zeros((CHUNK, VIEW, VIEW, 3), np.uint8)
            block[:hi - lo] = cache[lo:hi]
            g = put(g, block, np.int32(lo))
        g.block_until_ready()
        return g

    perm_np = np.stack([dihedral(np.arange(VIEW * VIEW).reshape(VIEW, VIEW, 1), k)[..., 0].ravel()
                        for k in range(N_VIEWS)]).astype(np.int32)
    centre_d = jnp.asarray(CENTRE_IDS)
    outer_d = jnp.asarray(OUTER_IDS)

    @jax.jit
    def sample(c, tg, perm, i):
        key = jax.random.fold_in(jax.random.PRNGKey(1), i)
        k1, k2, k3 = jax.random.split(key, 3)
        rows = jax.random.randint(k1, (BATCH,), 0, n)
        x = jnp.take(c, rows, axis=0).reshape(BATCH, VIEW * VIEW, 3)
        ks = jax.random.randint(k2, (BATCH,), 0, N_VIEWS)
        x = x[jnp.arange(BATCH)[:, None], perm[ks]].reshape(BATCH, VIEW, VIEW, 3)
        y = jnp.take(tg, rows, axis=0)
        pick = jnp.argsort(jax.random.uniform(k3, (BATCH, OUTER_IDS.shape[0])), axis=1)[:, :N_OUTER_KEEP]
        keep = jnp.concatenate([jnp.broadcast_to(centre_d, (BATCH, CENTRE_IDS.shape[0])), outer_d[pick]], axis=1)
        return x, y, keep.astype(jnp.int32)

    stop = threading.Event()
    threads = []
    gcache = None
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
                p = progress()
                keep = full_keep_np if p >= FULL_FROM else np_keep(rng, BATCH)
                fit(augment(x, rng), keep, targets[rows], rate(p))
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()
        cache.flush()

        if first_pass_done and ctx.time_left() > stop_before + 20:
            try:
                gcache = copy_to_device()
                gtgt = jnp.asarray(targets)
                perm_d = jnp.asarray(perm_np)
            except Exception:
                gcache = None

        if first_pass_done and gcache is not None:
            keep_full_d = jnp.asarray(full_keep_np)
            i = 0
            while ctx.time_left() > stop_before:
                p = progress()
                x, y, kd = sample(gcache, gtgt, perm_d, np.int32(i))
                i += 1
                fit(x, keep_full_d if p >= FULL_FROM else kd, y, rate(p))
        elif first_pass_done and ctx.time_left() > stop_before:
            ready = queue.Queue(maxsize=12)

            def sampler(seed):
                r = np.random.default_rng(seed)
                while not stop.is_set():
                    rows = np.sort(r.integers(0, n, size=BATCH))
                    item = (augment(np.asarray(cache[rows]), r), np_keep(r, BATCH), targets[rows])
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
                    x, kd, y = ready.get(timeout=1.0)
                except queue.Empty:
                    continue
                p = progress()
                fit(x, full_keep_np if p >= FULL_FROM else kd, y, rate(p))

        if state["prev"] is not None:
            ctx.step(BATCH, float(state["prev"]))
            state["prev"] = None
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
        pool.terminate()
        gcache = None
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    for var, val in zip(model.trainable_variables, state["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, state["ntv"]):
        var.assign(val)

    final_tv = [v.value for v in model.trainable_variables]
    final_ntv = [v.value for v in model.non_trainable_variables]
    infer = jax.jit(lambda tv, ntv, x, k: model.stateless_call(tv, ntv, [x, k], training=False)[0])
    keep_pred = np.ascontiguousarray(np.tile(np.arange(N_TOKENS, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, 1)))

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(infer(final_tv, final_ntv, x, keep_pred), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
