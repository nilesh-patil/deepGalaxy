"""Token dropping on the GPU-cache pipeline, with the answer posed as one softmax per question.

This file rebuilds the best pipeline so far (672b10e2a09a plus its token-dropping schedule) from its description,
because its source was not shown. Then it changes ONE thing, the target.

Pipeline (rebuilt as described):
* First pass: 7 spawn loader processes decode every image once. The view is the central 128 px of
  img.reduce(2), which is the central 256 px at half resolution, as uint8. The workers write it into a numpy
  memmap and return it. Each full batch of 128 is trained on as it arrives; the remainder batch is only cached.
* After the pass: the cache and the targets are put on the GPU. A jitted sample() draws random rows. A random
  dihedral element per image is applied on the GPU inside the training step, as a precomputed (8, H*W)
  permutation gather. If the GPU copy fails, CPU sampler threads feed batches from the memmap instead.
* Model: uint8 view -> weightless shifted patch tokens (the view plus 4 copies shifted 8 px diagonally,
  zero padded, 15 channels, 8x8 grid of 16 px patches, 3840 numbers each, as in arXiv:2112.13492) -> weightless
  token selection by a one-hot einsum -> LayerNorm -> Dense(192) patch projection -> learned positions looked
  up at the kept ids -> 6 pre-norm blocks (MHA 3 heads, MLP 768 gelu) -> LayerNorm -> mean over tokens ->
  Dense(30, float32). Mixed bfloat16.
* Token dropping: for the first 80% of the time, keep the 16 central tokens (rows and columns 2..5) plus 16 of
  the 48 outer tokens, chosen at random per image. After that, and at test, keep all 64.
* Recipe: hand-written AdamW via stateless_call (0.9/0.999, eps 1e-7, decoupled weight decay 0.05), batch
  128, warm-up to 5e-4 over 5% of the time, then a cosine to 0. TTA is the mean over 8 dihedral views.

The ONE change (target): the 30 outputs are logits read as 10 groups, one softmax per question. The loss is the
masked MSE between those per-question probabilities and the vote fractions. The training loss is then exactly
the squared error the score measures, and each question's fractions sum to one by construction. On the older
pipeline this posing gave 0.1821 against 0.1829, so it is tried here on the token-dropping base. It adds no
per-image work.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "token dropping (16 central + 16 random outer of 64 shifted patch tokens for 80% of the time, all 64 after) with the answer posed as one softmax per question trained by masked MSE"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "masked mean squared error between per-question softmax probabilities and the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB uint8) plus 4 copies shifted 8 px diagonally, 8x8 grid of 16 px patches (3840 numbers each), linear projection, learned positions; 32 of 64 tokens kept in training until 80% of the budget"
FORMULATION_OUTPUT = "30 logits from the mean of the output tokens read as 10 groups with one softmax per question; masked MSE against the vote fractions of asked questions"
OUTPUT_RULE = "per question the softmax over its answers, averaged over 8 dihedral views, clipped to 0..1"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH          # 8
N_TOKENS = GRID * GRID        # 64
SHIFT = PATCH // 2            # 8 px diagonal shifts
CHANNELS = 15                 # 3 bands x (view + 4 shifted copies)
PATCH_DIM = PATCH * PATCH * CHANNELS
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
B1, B2, EPS = 0.9, 0.999, 1e-7
FULL_FROM = 0.8               # share of the budget after which all 64 tokens are kept
OUTER_KEEP = 16
PREDICT_BATCH = 64
WORKERS = 7
AHEAD = 24
CPU_THREADS = 5

CENTRAL = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
_CENTRAL_SET = set(CENTRAL.tolist())
OUTER = np.array([i for i in range(N_TOKENS) if i not in _CENTRAL_SET], np.int32)


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return np.ascontiguousarray(half[lo:lo + VIEW, lo:lo + VIEW, :3])


# --- loader processes: decode once, write into the memmap, hand the batch back ---
_SPLIT = None
_PATH = None
_SHAPE = None
_MM = None


def _init_worker(split, path, shape):
    global _SPLIT, _PATH, _SHAPE
    _SPLIT, _PATH, _SHAPE = split, path, shape


def _load(rows):
    global _MM
    if _MM is None:
        _MM = np.memmap(_PATH, dtype=np.uint8, mode="r+", shape=_SHAPE)
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _MM[rows] = x
    return x


def scratch_dir():
    best, free = None, -1
    for d in (tempfile.gettempdir(), os.getcwd(), os.path.expanduser("~")):
        try:
            f = shutil.disk_usage(d).free
        except OSError:
            continue
        if f > free and os.access(d, os.W_OK):
            best, free = d, f
    return tempfile.mkdtemp(prefix="view_cache_", dir=best)


def dihedral_perms():
    """(8, H*W) gather indices: output pixel j of variant k takes input pixel perms[k, j]."""
    a = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW)
    out = []
    for flip in (False, True):
        b = a[:, ::-1] if flip else a
        for r in range(4):
            out.append(np.rot90(b, r).reshape(-1))
    return np.stack(out).astype(np.int32)


def dihedral_views(x):
    """(n, H, W, 3) -> (8n, H, W, 3), view-major."""
    flipped = x[:, :, ::-1]
    parts = [np.rot90(x, r, axes=(1, 2)) for r in range(4)] + [np.rot90(flipped, r, axes=(1, 2)) for r in range(4)]
    return np.ascontiguousarray(np.concatenate(parts, axis=0))


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


def softmax_per_question(logits, groups):
    out = np.zeros_like(logits, dtype=np.float64)
    for lo, hi in groups:
        z = logits[:, lo:hi].astype(np.float64)
        z = np.exp(z - z.max(axis=1, keepdims=True))
        out[:, lo:hi] = z / z.sum(axis=1, keepdims=True)
    return out


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def build_model():
    import keras
    from keras import layers, ops

    class ShiftedPatchTokens(layers.Layer):
        """Weightless: view + 4 diagonally shifted copies, cut into 64 flattened 16 px patches."""

        def call(self, image):
            x = ops.cast(ops.cast(image, "float32") * (1.0 / 255.0), self.compute_dtype)
            p = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            copies = [x]
            for dy, dx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                y0 = SHIFT - dy * SHIFT
                x0 = SHIFT - dx * SHIFT
                copies.append(p[:, y0:y0 + VIEW, x0:x0 + VIEW, :])
            x = ops.concatenate(copies, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, CHANNELS))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, N_TOKENS, PATCH_DIM))

        def compute_output_shape(self, image_shape):
            return (image_shape[0], N_TOKENS, PATCH_DIM)

    class SelectTokens(layers.Layer):
        """Weightless: keep the tokens at the given ids (one-hot einsum)."""

        def call(self, tokens, keep):
            pick = ops.one_hot(keep, N_TOKENS, dtype=tokens.dtype)
            return ops.einsum("bkn,bnd->bkd", pick, tokens)

        def compute_output_shape(self, tokens_shape, keep_shape):
            return (tokens_shape[0], keep_shape[1], tokens_shape[2])

    class AddPositions(layers.Layer):
        """A learned (64, width) table, looked up at the kept ids and added."""

        def build(self, tokens_shape, keep_shape):
            self.table = self.add_weight(shape=(N_TOKENS, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens, keep):
            pick = ops.one_hot(keep, N_TOKENS, dtype=tokens.dtype)
            return tokens + ops.einsum("bkn,nd->bkd", pick, ops.cast(self.table, tokens.dtype))

        def compute_output_shape(self, tokens_shape, keep_shape):
            return tokens_shape

    class MeanOverTokens(layers.Layer):
        def call(self, x):
            return ops.mean(x, axis=1)

        def compute_output_shape(self, x_shape):
            return (x_shape[0], x_shape[2])

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    t = ShiftedPatchTokens(name="shifted_patch_tokens")(image)
    t = SelectTokens(name="select_tokens")(t, keep)
    t = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(t)
    x = layers.Dense(WIDTH, name="patch_projection")(t)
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
    x = MeanOverTokens(name="mean_over_tokens")(x)
    out = layers.Dense(30, dtype="float32", name="answers")(x)
    return keras.Model([image, keep], out, name="token_drop_encoder")


def cpu_feed(mm, targets, stop):
    """Fallback: random batches from the memmap, prepared by threads."""
    q = queue.Queue(maxsize=16)
    n = len(targets)

    def work(seed):
        rng = np.random.default_rng(seed)
        while not stop.is_set():
            rows = np.sort(rng.integers(0, n, BATCH))
            item = (np.asarray(mm[rows]), targets[rows])
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass

    for s in range(CPU_THREADS):
        threading.Thread(target=work, args=(100 + s,), daemon=True).start()
    return q


def train(ctx):
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    tmpdir = scratch_dir()
    path = os.path.join(tmpdir, "views.u8")
    shape = (n, VIEW, VIEW, 3)
    mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=shape)
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, shape))
    order = np.random.default_rng(0).permutation(n)
    chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
    pending = deque()
    nxt = 0
    while len(pending) < AHEAD and nxt < len(chunks):   # start decoding while JAX starts
        rows = chunks[nxt]
        nxt += 1
        pending.append((rows, pool.apply_async(_load, (rows,))))

    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    keras.config.set_dtype_policy("mixed_bfloat16")
    model = build_model()
    groups = question_groups(ctx.questions)

    perms = jnp.asarray(dihedral_perms())
    central = jnp.asarray(CENTRAL)
    outer = jnp.asarray(OUTER)
    step_key = jax.random.PRNGKey(1)
    sample_key = jax.random.PRNGKey(2)

    def loss_fn(tv, ntv, x, keep, y):
        logits, ntv = model.stateless_call(tv, ntv, [x, keep], training=True)
        logits = logits.astype(jnp.float32)
        probs = jnp.concatenate([jax.nn.softmax(logits[:, lo:hi], axis=-1) for lo, hi in groups], axis=1)
        mask = jnp.isfinite(y)
        yy = jnp.where(mask, y, 0.0)
        d = jnp.where(mask, probs - yy, 0.0)
        loss = jnp.sum(d * d) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv

    def step(tv, m, v, ntv, i, lr, x, y, full):
        key = jax.random.fold_in(step_key, i)
        k_aug, k_keep = jax.random.split(key)
        b = x.shape[0]
        which = jax.random.randint(k_aug, (b,), 0, 8)
        flat = jnp.reshape(x, (b, VIEW * VIEW, 3))
        flat = flat[jnp.arange(b)[:, None], perms[which]]
        xa = jnp.reshape(flat, (b, VIEW, VIEW, 3))
        if full:
            keep = jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32), (b, N_TOKENS))
        else:
            noise = jax.random.uniform(k_keep, (b, OUTER.shape[0]))
            pick = jnp.argsort(noise, axis=1)[:, :OUTER_KEEP]
            keep = jnp.concatenate([jnp.broadcast_to(central, (b, central.shape[0])), outer[pick]], axis=1)
        (loss, ntv), grads = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, xa, keep, y)
        t = jnp.asarray(i, jnp.float32) + 1.0
        c1 = 1.0 - B1 ** t
        c2 = 1.0 - B2 ** t
        new_tv, new_m, new_v = [], [], []
        for w, g, mi, vi in zip(tv, grads, m, v):
            g = g.astype(jnp.float32)
            mi = B1 * mi + (1.0 - B1) * g
            vi = B2 * vi + (1.0 - B2) * g * g
            w = w - lr * (mi / c1) / (jnp.sqrt(vi / c2) + EPS) - lr * WEIGHT_DECAY * w
            new_tv.append(w)
            new_m.append(mi)
            new_v.append(vi)
        return new_tv, new_m, new_v, ntv, loss

    step_jit = jax.jit(step, static_argnames=("full",), donate_argnums=(0, 1, 2))

    def sample(cache, tgt, i):
        key = jax.random.fold_in(sample_key, i)
        rows = jax.random.randint(key, (BATCH,), 0, cache.shape[0])
        return jnp.take(cache, rows, axis=0), jnp.take(tgt, rows, axis=0)

    sample_jit = jax.jit(sample)

    tv = [jnp.array(var.value) for var in model.trainable_variables]
    ntv = [jnp.array(var.value) for var in model.non_trainable_variables]
    m = [jnp.zeros_like(w) for w in tv]
    v = [jnp.zeros_like(w) for w in tv]
    state = {"tv": tv, "m": m, "v": v, "ntv": ntv, "i": 0, "loss": None}

    def optimiser_step(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        full = bool(done >= FULL_FROM)
        out = step_jit(state["tv"], state["m"], state["v"], state["ntv"], state["i"],
                       float(rate(done)), x, y, full=full)
        state["tv"], state["m"], state["v"], state["ntv"], loss = out
        if state["loss"] is not None:
            ctx.step(BATCH, float(state["loss"]))   # previous step's loss, read after this one is queued
        state["loss"] = loss
        state["i"] += 1

    # --- first pass: decode, cache, train on each full batch as it arrives ---
    complete = False
    while ctx.time_left() > stop_before:
        while len(pending) < AHEAD and nxt < len(chunks):
            rows = chunks[nxt]
            nxt += 1
            pending.append((rows, pool.apply_async(_load, (rows,))))
        if not pending:
            complete = True
            break
        rows, job = pending.popleft()
        x = job.get()
        if len(rows) == BATCH:
            optimiser_step(x, targets[rows])
    pool.terminate()

    # --- later passes: sample from the cache ---
    if complete and ctx.time_left() > stop_before:
        cache = None
        tgt = None
        try:
            cache = jax.device_put(np.asarray(mm))
            tgt = jax.device_put(targets)
            cache.block_until_ready()
        except Exception:
            cache = None
            tgt = None
        if cache is not None:
            j = 0
            while ctx.time_left() > stop_before:
                x, y = sample_jit(cache, tgt, j)
                j += 1
                optimiser_step(x, y)
            cache = None
            tgt = None
        else:
            stop = threading.Event()
            q = cpu_feed(mm, targets, stop)
            while ctx.time_left() > stop_before:
                try:
                    x, y = q.get(timeout=2.0)
                except queue.Empty:
                    continue
                optimiser_step(x, y)
            stop.set()

    if state["loss"] is not None:
        ctx.step(BATCH, float(state["loss"]))
        state["loss"] = None
    jax.block_until_ready(state["tv"])
    for var, val in zip(model.trainable_variables, state["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, state["ntv"]):
        var.assign(val)

    try:
        del mm
        shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception:
        pass

    full_keep = np.tile(np.arange(N_TOKENS, dtype=np.int32), (8 * PREDICT_BATCH, 1))

    def predict(images):
        x = np.stack([view(im) for im in images])
        k = len(x)
        if k < PREDICT_BATCH:   # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - k,) + x.shape[1:], np.uint8)])
        views = dihedral_views(x)
        logits = np.asarray(model.predict_on_batch([views, full_keep]), dtype=np.float64)
        probs = softmax_per_question(logits, groups).reshape(8, PREDICT_BATCH, 30).mean(axis=0)[:k]
        return np.clip(probs, 0.0, 1.0)

    return {"predict": predict, "model": model}
