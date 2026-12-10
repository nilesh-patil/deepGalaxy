"""Rebuilt from the description of the current best pipeline (the token-dropping file on the GPU-cache
pipeline); its source was not shown. The answer is posed differently: ONE change, category "target".

The rebuilt base, as described:
  * First pass: 7 spawn workers decode every image once. Each worker cuts the central 128 px of img.reduce(2)
    (the central 256 px at half resolution, uint8) and writes it into a numpy memmap. Training runs on each
    full batch of 128 as it arrives.
  * After the pass, the pool stops. The uint8 view cache and the targets are copied to the GPU in chunks, and
    a jitted sampler draws random rows and applies a random dihedral element per image. That element is a
    precomputed (8, H*W) pixel permutation gather. If the GPU copy fails, CPU sampler threads feed the steps.
  * Input path: uint8 (128,128,3) -> Rescaling -> weightless shifted patch tokens (the view plus 4 copies
    shifted 8 px diagonally, 15 channels, 8x8 grid of 16 px patches) -> weightless token selection (one-hot
    einsum) -> layer norm -> Dense(192) patch projection -> learned positions looked up at the kept ids ->
    6 pre-norm blocks (3 heads, MLP 768) -> layer norm -> mean over tokens -> 30 outputs.
  * Token dropping: for the first 80% of the time, the 16 central tokens (rows and columns 2..5) plus 16 of
    the 48 outer tokens, chosen at random per image. After that, and at test, all 64.
  * Recipe: bfloat16 mixed precision, and a hand-written AdamW step (0.9/0.999, eps 1e-7, decoupled weight
    decay 0.05) over model.stateless_call, jitted with donated weights and moments. Batch 128, warm-up to
    5e-4 over 5% of the time, then cosine to zero. The loss of step i is read after step i+1 is queued. At
    test, the mean over the 8 dihedral views.

The ONE change (target): the base reads 30 independent sigmoids. Here the 30 outputs are logits, grouped
into the 10 questions, with one softmax per question over its answers. A question's predicted fractions then
always sum to one, as the volunteer vote fractions do. The training loss stays the masked MSE on the vote
fractions of asked questions. That MSE matches the score directly; cross-entropy did not. In the earlier
1200 s runs this posing gave 0.1821 against 0.1829 for sigmoids on the same pipeline, and it costs nothing
per image.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "token dropping rebuilt on the GPU-cache pipeline, with the answer posed as one softmax per question over its answers (fractions sum to 1 per question), still trained with masked MSE"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between the per-question softmax probabilities and the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px uint8), random dihedral transform, view plus 4 copies shifted 8 px diagonally (15 ch), 8x8 grid of 16 px patches; first 80% of the time 32 tokens kept (16 central + 16 random outer), then all 64; layer norm, linear embedding, learned positions"
FORMULATION_OUTPUT = "30 logits from the mean of the output tokens, grouped into the 10 questions with one softmax per question over its answers; masked MSE of those probabilities against the vote fractions of asked questions"
OUTPUT_RULE = "the per-question softmax probabilities (written in the 30-answer order), with all 64 tokens kept, averaged over the 8 dihedral views of the image are the 30 vote fractions"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOK = GRID * GRID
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
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-7
DROP_UNTIL = 0.8
N_OUTER_KEEP = 16
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
SAMPLER_THREADS = 5
PUT_CHUNK = 16384

CENTRE_IDS = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER_IDS = np.array([i for i in range(N_TOK) if i not in set(CENTRE_IDS.tolist())], np.int32)
ALL_IDS = np.arange(N_TOK, dtype=np.int32)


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


def dihedral_perms():
    """(8, H*W) int32: out_flat[i] = in_flat[perm[k, i]] is dihedral element k."""
    idx = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW, 1)
    return np.stack([np.ascontiguousarray(dihedral(idx, k)).reshape(-1) for k in range(N_VIEWS)]).astype(np.int32)


def keep_np(rng, b, drop):
    """Token ids to keep for a batch, on the CPU."""
    if not drop:
        return np.ascontiguousarray(np.broadcast_to(ALL_IDS, (b, N_TOK))).astype(np.int32)
    pick = np.argsort(rng.random((b, len(OUTER_IDS))), axis=1)[:, :N_OUTER_KEEP]
    centre = np.broadcast_to(CENTRE_IDS, (b, len(CENTRE_IDS)))
    return np.concatenate([centre, OUTER_IDS[pick]], axis=1).astype(np.int32)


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
    gather = np.zeros((n_q, max_a), np.int32)
    invalid = np.zeros((1, n_q, max_a), np.float32)
    start = 0
    for q, s in enumerate(sizes):
        gather[q, :s] = start + np.arange(s)
        invalid[0, q, s:] = -1e9
        start += s
    gather = gather.reshape(-1)
    back = np.concatenate([q * max_a + np.arange(s) for q, s in enumerate(sizes)]).astype(np.int32)
    n_out = int(sum(sizes))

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
            return ops.reshape(x, (-1, N_TOK, PATCH_DIM))

        def compute_output_shape(self, shape):
            return (shape[0], N_TOK, PATCH_DIM)

    class SelectTokens(layers.Layer):
        """Keep the tokens listed in the keep input (one-hot einsum gather). No weights."""

        def call(self, inputs):
            x, keep = inputs
            oh = ops.cast(ops.one_hot(keep, N_TOK), x.dtype)
            return ops.einsum("bkn,bnd->bkd", oh, x)

        def compute_output_shape(self, shapes):
            xs, ks = shapes
            return (xs[0], ks[1], xs[2])

    class AddPositions(layers.Layer):
        """One learned vector per grid position, looked up at the kept ids and added to the tokens."""

        def build(self, shapes):
            self.table = self.add_weight(shape=(N_TOK, shapes[0][-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            x, keep = inputs
            oh = ops.cast(ops.one_hot(keep, N_TOK), x.dtype)
            return x + ops.einsum("bkn,nd->bkd", oh, ops.cast(self.table, x.dtype))

        def compute_output_shape(self, shapes):
            return shapes[0]

    class QuestionSoftmax(layers.Layer):
        """30 logits -> one softmax per question over its answers -> 30 fractions in order. No weights."""

        def call(self, logits):
            logits = ops.cast(logits, "float32")
            g = ops.reshape(ops.take(logits, gather, axis=1), (-1, n_q, max_a)) + invalid
            p = ops.softmax(g, axis=-1)
            return ops.take(ops.reshape(p, (-1, n_q * max_a)), back, axis=1)

        def compute_output_shape(self, shape):
            return (shape[0], n_out)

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
    logits = layers.Dense(n_out, dtype="float32", name="answers")(x)
    out = QuestionSoftmax(dtype="float32", name="question_softmax")(logits)
    return keras.Model([image, keep], out, name="question_softmax_encoder")


def masked_mse_keras(y_true, y_pred):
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
    assert sum(sizes) == 30
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_model(sizes)
    model.compile(optimizer="adam", loss=masked_mse_keras)
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    def progress():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    # ---- hand-written AdamW step over stateless_call ----
    tv0 = [jnp.array(v.value) for v in model.trainable_variables]
    ntv0 = [jnp.array(v.value) for v in model.non_trainable_variables]
    m0 = [jnp.zeros_like(w) for w in tv0]
    v0 = [jnp.zeros_like(w) for w in tv0]
    t0 = jnp.zeros((), jnp.float32)

    def loss_fn(tv, ntv, x, keep, y):
        pred, ntv_new = model.stateless_call(tv, ntv, [x, keep], training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv_new

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def _step(tv, ntv, m, v, t, x, keep, y, lr):
        (loss, ntv), g = grad_fn(tv, ntv, x, keep, y)
        t = t + 1.0
        c1 = 1.0 - jnp.power(BETA1, t)
        c2 = 1.0 - jnp.power(BETA2, t)
        m = [BETA1 * a + (1.0 - BETA1) * b for a, b in zip(m, g)]
        v = [BETA2 * a + (1.0 - BETA2) * b * b for a, b in zip(v, g)]
        tv = [w * (1.0 - lr * WEIGHT_DECAY) - lr * (a / c1) / (jnp.sqrt(b / c2) + EPS)
              for w, a, b in zip(tv, m, v)]
        return tv, ntv, m, v, t, loss

    step = jax.jit(_step, donate_argnums=(0, 1, 2, 3))
    st = {"state": (tv0, ntv0, m0, v0, t0), "prev": None}

    def run(x, keep, y):
        lr = np.float32(rate(progress()))
        tv, ntv, m, v, t = st["state"]
        tv, ntv, m, v, t, loss = step(tv, ntv, m, v, t, x, keep, y, lr)
        st["state"] = (tv, ntv, m, v, t)
        if st["prev"] is not None:
            ctx.step(BATCH, float(st["prev"]))
        st["prev"] = loss

    # ---- jitted GPU sampler ----
    perms_dev = jnp.asarray(dihedral_perms())
    centre_dev = jnp.asarray(CENTRE_IDS)
    outer_dev = jnp.asarray(OUTER_IDS)

    def _sample(cache_d, targ_d, key, drop):
        key, k1, k2, k3 = jax.random.split(key, 4)
        rows = jax.random.randint(k1, (BATCH,), 0, cache_d.shape[0])
        x = jnp.take(cache_d, rows, axis=0).reshape(BATCH, VIEW * VIEW, 3)
        ks = jax.random.randint(k2, (BATCH,), 0, N_VIEWS)
        p = jnp.take(perms_dev, ks, axis=0)
        x = jax.vmap(lambda img, q: jnp.take(img, q, axis=0))(x, p).reshape(BATCH, VIEW, VIEW, 3)
        y = jnp.take(targ_d, rows, axis=0)
        if drop:
            noise = jax.random.uniform(k3, (BATCH, len(OUTER_IDS)))
            pick = jnp.argsort(noise, axis=1)[:, :N_OUTER_KEEP]
            outer = jnp.take(outer_dev, pick)
            centre = jnp.broadcast_to(centre_dev, (BATCH, len(CENTRE_IDS)))
            keep = jnp.concatenate([centre, outer], axis=1).astype(jnp.int32)
        else:
            keep = jnp.broadcast_to(jnp.arange(N_TOK, dtype=jnp.int32), (BATCH, N_TOK))
        return key, x, keep, y

    sample = jax.jit(_sample, static_argnums=(3,))

    def _put(c, chunk, lo):
        return jax.lax.dynamic_update_slice(c, chunk, (lo, 0, 0, 0))

    put = jax.jit(_put, donate_argnums=(0,))

    stop = threading.Event()
    threads = []
    cache_d = None
    targ_d = None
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
                run(augment(x, rng), keep_np(rng, BATCH, progress() < DROP_UNTIL), targets[rows])
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            try:
                size = min(PUT_CHUNK, n)
                cache_d = jnp.zeros((n, VIEW, VIEW, 3), jnp.uint8)
                lo = 0
                while lo < n:
                    s = min(lo, n - size)
                    cache_d = put(cache_d, np.array(cache[s:s + size]), np.int32(s))
                    lo = s + size
                targ_d = jnp.asarray(targets)
                jax.block_until_ready(cache_d)
            except Exception:
                cache_d = None
                targ_d = None

            if cache_d is not None:
                key = jax.random.PRNGKey(1)
                while ctx.time_left() > stop_before:
                    drop = progress() < DROP_UNTIL
                    key, x, keep, y = sample(cache_d, targ_d, key, drop)
                    run(x, keep, y)
            else:
                ready = queue.Queue(maxsize=12)

                def sampler(seed):
                    r = np.random.default_rng(seed)
                    while not stop.is_set():
                        rows = np.sort(r.integers(0, n, size=BATCH))
                        item = (augment(np.asarray(cache[rows]), r), targets[rows])
                        while not stop.is_set():
                            try:
                                ready.put(item, timeout=0.5)
                                break
                            except queue.Full:
                                continue

                for s_ in range(SAMPLER_THREADS):
                    t_ = threading.Thread(target=sampler, args=(1000 + s_,), daemon=True)
                    t_.start()
                    threads.append(t_)
                while ctx.time_left() > stop_before:
                    try:
                        x, y = ready.get(timeout=1.0)
                    except queue.Empty:
                        continue
                    run(x, keep_np(rng, BATCH, progress() < DROP_UNTIL), y)
        if st["prev"] is not None:
            ctx.step(BATCH, float(st["prev"]))
            st["prev"] = None
    finally:
        stop.set()
        for t_ in threads:
            t_.join(timeout=5)
        pool.terminate()
        cache_d = None
        targ_d = None
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    tv, ntv, _, _, _ = st["state"]
    for var, val in zip(model.trainable_variables, tv):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, ntv):
        var.assign(val)
    st["state"] = None

    all_keep = np.ascontiguousarray(np.broadcast_to(ALL_IDS, (N_VIEWS * PREDICT_BATCH, N_TOK))).astype(np.int32)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch([x, all_keep]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
