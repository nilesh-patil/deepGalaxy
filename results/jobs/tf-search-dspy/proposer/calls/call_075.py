"""Rebuilt from the description of the current best pipeline (the token-dropping file on the GPU-cache base;
its source was not shown), with ONE change: how the answer is posed.

Rebuilt pipeline, as described:
  * First pass: 7 spawn workers decode every image (central 256 px at half resolution, a 128 px uint8 view).
    They write the views into a numpy memmap and return them. Training runs on every full batch of 128 as it
    arrives, with numpy dihedral augmentation on the batch.
  * After the pass the cache and the targets go to the GPU. A jitted sampler draws random rows and applies a
    random dihedral element per image through a precomputed (8, H*W) index gather. It also draws the kept
    token ids. If the GPU copy fails, CPU sampler threads feed the steps instead.
  * Model:
      - uint8 input, then Rescaling;
      - weightless shifted patch tokens: the view plus 4 copies shifted 8 px diagonally, 15 channels, an 8x8
        grid of 16 px patches;
      - token selection by ids (one-hot einsum);
      - layer norm, then ONE Dense patch projection to 192;
      - learned positions looked up at the same ids;
      - 6 pre-norm blocks (MHA with 3 heads, MLP 768);
      - layer norm, then the mean over tokens.
  * Token dropping: for the first 80% of the time the model keeps the 16 central tokens plus 16 of the 48
    outer tokens, chosen at random per image. After that, and at test, it keeps all 64.
  * The training step is written by hand: jax.value_and_grad over model.stateless_call, then AdamW (0.9/0.999,
    eps 1e-7, decoupled weight decay 0.05). It is jitted with the weights and moments donated.
  * Recipe: bfloat16 mixed precision, batch 128, warm-up to 5e-4 over 5% of the time, then cosine to 0.
  * Test: 8 dihedral views, mean over views.

The change (target): the base reads 30 independent sigmoids. Here the 30 logits go through one softmax per
question over that question's answers, so the predicted fractions of each question sum to one, as the
targets do. Training is still masked MSE against the vote fractions of the asked questions, which is the
metric itself. On the older pipeline this pairing gave 0.1821 against 0.1829 for sigmoids. It adds no cost
per image and no extra compilation.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "token-dropping best rebuilt from its description, with the answer posed as one softmax per question (10 groups over the 30 logits) trained with masked MSE on the vote fractions"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between the per-question softmax fractions and the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB), random dihedral transform, view + 4 copies shifted 8 px diagonally (15 channels), 8x8 grid of 16 px patches, layer norm + linear embedding, learned positions; first 80% of time keep 16 central + 16 random outer tokens, then all 64"
FORMULATION_OUTPUT = "mean of the output tokens -> 30 logits -> one softmax per question over its answers (fractions sum to 1 per question); masked MSE against the vote fractions of asked questions"
OUTPUT_RULE = "the per-question softmax fractions (30 answers in order) with all 64 tokens kept, averaged over the 8 dihedral views of the image and clipped to 0..1, are the 30 vote fractions"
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

CENTRAL = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER = np.array([i for i in range(N_TOKENS) if i not in set(CENTRAL.tolist())], np.int32)
ALL_IDS = np.arange(N_TOKENS, dtype=np.int32)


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


def keep_np(rng, full):
    """Token ids kept for one batch (numpy): all 64, or 16 central + 16 random outer ones."""
    if full:
        return np.tile(ALL_IDS, (BATCH, 1))
    order = np.argsort(rng.random((BATCH, len(OUTER))), axis=1)[:, :N_OUTER_KEEP]
    return np.concatenate([np.tile(CENTRAL, (BATCH, 1)), OUTER[order]], axis=1).astype(np.int32)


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
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
    pad_index = np.full((n_q, max_a), n_out, np.int32)
    flat_pos = np.zeros((n_out,), np.int32)
    for q, s in enumerate(sizes):
        for a in range(s):
            pad_index[q, a] = offsets[q] + a
            flat_pos[offsets[q] + a] = q * max_a + a
    pad_index = pad_index.reshape(-1)

    class ShiftedPatches(layers.Layer):
        """View + 4 diagonal half-patch shifts (zero filled), cut into flattened 16 px patches. No weights."""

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
            x, keep = inputs
            sel = ops.one_hot(keep, N_TOKENS, dtype=x.dtype)
            return ops.einsum("bkn,bnd->bkd", sel, x)

        def compute_output_shape(self, shapes):
            return (shapes[0][0], shapes[1][1], shapes[0][2])

    class AddPositions(layers.Layer):
        """One learned vector per grid position, looked up at the kept ids and added to the tokens."""

        def build(self, shapes):
            self.table = self.add_weight(shape=(N_TOKENS, shapes[0][-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            x, keep = inputs
            sel = ops.one_hot(keep, N_TOKENS, dtype=x.dtype)
            return x + ops.einsum("bkn,nd->bkd", sel, ops.cast(self.table, x.dtype))

        def compute_output_shape(self, shapes):
            return shapes[0]

    class MeanTokens(layers.Layer):
        """Mean over the token axis."""

        def call(self, x):
            return ops.mean(x, axis=1)

        def compute_output_shape(self, shape):
            return (shape[0], shape[2])

    class QuestionSoftmax(layers.Layer):
        """30 logits -> one softmax per question over its answers -> 30 fractions in the original order."""

        def call(self, logits):
            logits = ops.cast(logits, "float32")
            ext = ops.concatenate([logits, ops.zeros_like(logits[:, :1]) - 1e9], axis=1)
            g = ops.reshape(ops.take(ext, pad_index, axis=1), (-1, n_q, max_a))
            p = ops.reshape(ops.softmax(g, axis=-1), (-1, n_q * max_a))
            return ops.take(p, flat_pos, axis=1)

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
    x = MeanTokens(name="mean_tokens")(x)
    logits = layers.Dense(n_out, dtype="float32", name="answer_logits")(x)
    out = QuestionSoftmax(dtype="float32", name="answers")(logits)
    return keras.Model([image, keep], out, name="question_softmax_encoder")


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

    def done_fraction():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    def loss_fn(tv, ntv, x, keep, y):
        pred, ntv2 = model.stateless_call(tv, ntv, [x, keep], training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        d = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(d * d) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv2

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    b1, b2, eps = 0.9, 0.999, 1e-7

    def train_step(tv, ntv, m, v, x, keep, y, lr, t):
        (loss, ntv), g = grad_fn(tv, ntv, x, keep, y)
        c1 = 1.0 - b1 ** t
        c2 = 1.0 - b2 ** t
        new_tv, new_m, new_v = [], [], []
        for w, gi, mi, vi in zip(tv, g, m, v):
            gi = gi.astype(jnp.float32)
            mi = b1 * mi + (1.0 - b1) * gi
            vi = b2 * vi + (1.0 - b2) * gi * gi
            w = w - lr * WEIGHT_DECAY * w - lr * (mi / c1) / (jnp.sqrt(vi / c2) + eps)
            new_tv.append(w)
            new_m.append(mi)
            new_v.append(vi)
        return new_tv, ntv, new_m, new_v, loss

    step_jit = jax.jit(train_step, donate_argnums=(0, 1, 2, 3))

    central_j = jnp.asarray(CENTRAL)
    outer_j = jnp.asarray(OUTER)
    all_j = jnp.asarray(ALL_IDS)

    def sample(i, data, tgt, perm, full):
        key = jax.random.fold_in(jax.random.PRNGKey(7), i)
        k1, k2, k3 = jax.random.split(key, 3)
        rows = jax.random.randint(k1, (BATCH,), 0, data.shape[0])
        x = jnp.take(data, rows, axis=0).reshape(BATCH, VIEW * VIEW, 3)
        ks = jax.random.randint(k2, (BATCH,), 0, N_VIEWS)
        p = jnp.take(perm, ks, axis=0)
        x = jax.vmap(lambda im, pp: jnp.take(im, pp, axis=0))(x, p).reshape(BATCH, VIEW, VIEW, 3)
        y = jnp.take(tgt, rows, axis=0)
        if full:
            keep = jnp.broadcast_to(all_j, (BATCH, N_TOKENS))
        else:
            order = jnp.argsort(jax.random.uniform(k3, (BATCH, len(OUTER))), axis=1)[:, :N_OUTER_KEEP]
            keep = jnp.concatenate([jnp.broadcast_to(central_j, (BATCH, len(CENTRAL))),
                                    jnp.take(outer_j, order)], axis=1)
        return x, y, keep.astype(jnp.int32)

    sample_jit = jax.jit(sample, static_argnames=("full",))

    idx = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW, 1)
    perm_np = np.stack([np.ascontiguousarray(dihedral(idx, k)).reshape(-1) for k in range(N_VIEWS)]).astype(np.int32)

    state = {
        "tv": [jnp.array(v.value) for v in model.trainable_variables],
        "ntv": [jnp.array(v.value) for v in model.non_trainable_variables],
        "t": 0,
        "last": None,
    }
    state["m"] = [jnp.zeros_like(w) for w in state["tv"]]
    state["v"] = [jnp.zeros_like(w) for w in state["tv"]]

    def run(x, y, keep):
        lr = np.float32(rate(done_fraction()))
        state["t"] += 1
        tv, ntv, m, v, loss = step_jit(state["tv"], state["ntv"], state["m"], state["v"],
                                       x, keep, y, lr, np.float32(state["t"]))
        state["tv"], state["ntv"], state["m"], state["v"] = tv, ntv, m, v
        if state["last"] is not None:
            ctx.step(BATCH, float(state["last"]))
        state["last"] = loss

    stop = threading.Event()
    threads = []
    data_dev = None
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
                full = done_fraction() >= FULL_FROM
                run(augment(x, rng), targets[rows], keep_np(rng, full))
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            cache.flush()
            try:
                data_dev = jax.device_put(np.asarray(cache))
                tgt_dev = jax.device_put(targets)
                perm_dev = jax.device_put(perm_np)
                data_dev.block_until_ready()
            except Exception:
                data_dev = None

            if data_dev is not None:
                i = 0
                while ctx.time_left() > stop_before:
                    full = done_fraction() >= FULL_FROM
                    x, y, keep = sample_jit(np.int32(i), data_dev, tgt_dev, perm_dev, full=full)
                    run(x, y, keep)
                    i += 1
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

                for s in range(SAMPLER_THREADS):
                    t = threading.Thread(target=sampler, args=(1000 + s,), daemon=True)
                    t.start()
                    threads.append(t)
                while ctx.time_left() > stop_before:
                    try:
                        x, y = ready.get(timeout=1.0)
                    except queue.Empty:
                        continue
                    full = done_fraction() >= FULL_FROM
                    run(x, y, keep_np(rng, full))
        if state["last"] is not None:
            ctx.step(BATCH, float(state["last"]))
            state["last"] = None
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
        pool.terminate()
        data_dev = None
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    for var, val in zip(model.trainable_variables, state["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, state["ntv"]):
        var.assign(val)

    keep_all = np.tile(ALL_IDS, (N_VIEWS * PREDICT_BATCH, 1)).astype(np.int32)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.ascontiguousarray(np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]))
        out = np.asarray(model.predict_on_batch([x, keep_all]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
