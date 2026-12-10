"""Token dropping plus a per-question softmax trained with masked MSE.

This file rebuilds, from their written descriptions, two things whose source was not shown to the author:
the fastest pipeline (672b10e2a09a) and the token-dropping schedule on top of it.

The rebuilt pipeline:
* First pass: 7 spawn loader processes decode every training image once. Each one writes the central
  256 px at half resolution (a 128 px uint8 view from img.reduce(2)) into a numpy memmap, and returns only
  the row numbers. The main process trains on every full batch of 128 as it arrives.
* After the pass: the memmap (about 8.4 GB) and the targets are copied to the GPU. A jitted sampler draws
  random rows. If the GPU copy fails, the file falls back to CPU sampler threads.
* Augmentation: a random dihedral element per image, done inside the jitted training step as a
  precomputed (8, H*W) permutation gather.
* Model: uint8 input, then x/255, then weightless shifted patch tokens (the view plus 4 copies shifted
  8 px diagonally, zero padded, 15 channels, 8x8 grid of 16 px patches, 3840 numbers each). Then a
  weightless token selection (one-hot einsum), LayerNorm, one Dense patch projection to 192, learned
  positions looked up at the kept ids, 6 pre-norm blocks (3 heads, MLP 768), LayerNorm, and the mean
  over tokens.
* Training: mixed bfloat16. A hand-written AdamW step (0.9/0.999, eps 1e-7, decoupled decay 0.05) over
  stateless_call, jitted with donated weights and moments, batch 128. The learning rate warms up to
  5e-4 over 5% of the time, then follows a cosine to zero.
* Token dropping: for the first 80% of the time, keep the 16 centre tokens (rows and columns 2..5) and 16
  of the 48 outer tokens, chosen at random per image. After that, and at test time, keep all 64.
* Test-time augmentation: the mean over the 8 dihedral views.

THE ONE CHANGE (target): the 30 outputs are read as 10 groups, one per question, and a softmax is taken
inside each group inside the model, so the fractions of every question sum to one. The loss stays the
masked MSE against the vote fractions of the asked questions. On the older pipeline this posing gave
0.1821 against 0.1829 for 30 sigmoids, at no extra cost per image.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading

import numpy as np

IDEA = "token dropping (16 centre + 16 random outer of 64 tokens for 80% of the time) with the answer posed as one softmax per question inside the model, trained by masked MSE on the vote fractions"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "masked mean squared error between the per-question softmax fractions and the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px uint8 RGB, random dihedral element) plus 4 copies shifted 8 px diagonally, 8x8 grid of 16 px patches (3840 numbers each); 32 of 64 tokens kept (16 centre, 16 random outer) for 80% of the time, then all 64; learned positions"
FORMULATION_OUTPUT = "30 logits from the mean of the output tokens, one softmax per question (10 groups) inside the model; masked MSE against the vote fractions of asked questions"
OUTPUT_RULE = "per question the softmax over its answers gives its vote fractions (sum to one per question); mean over 8 dihedral views with all 64 tokens, clipped to 0..1"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH          # 8
N_TOK = GRID * GRID           # 64
SHIFT = 8
CHANNELS = 15                 # the view plus 4 shifted copies, 3 bands each
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
FULL_FROM = 0.8               # share of the time after which all 64 tokens are kept
KEEP_OUTER = 16
PREDICT_BATCH = 64
WORKERS = 7

CENTRE_IDS = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], dtype=np.int32)
OUTER_IDS = np.array([i for i in range(N_TOK) if i not in set(CENTRE_IDS.tolist())], dtype=np.int32)


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return np.ascontiguousarray(half[lo:lo + VIEW, lo:lo + VIEW, :3])


# --- loader processes: decode images and write their views into the shared memmap ---
_SPLIT = None
_MM = None


def _init_worker(split, path, shape):
    global _SPLIT, _MM
    _SPLIT = split
    _MM = np.memmap(path, dtype=np.uint8, mode="r+", shape=shape)


def _fill(rows):
    for i in rows:
        _MM[int(i)] = view(_SPLIT.image(int(i)))
    return rows


def cache_dir():
    best, best_free = tempfile.gettempdir(), -1
    for d in (tempfile.gettempdir(), "/var/tmp", os.getcwd(), os.path.expanduser("~")):
        try:
            free = shutil.disk_usage(d).free
        except Exception:
            continue
        if free > best_free and os.access(d, os.W_OK):
            best, best_free = d, free
    return best


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


def dihedral_perms():
    """(8, H*W) source-pixel index for each output pixel, for the 8 rotations and flips."""
    idx = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW)
    out = []
    for flip in (False, True):
        base = idx[:, ::-1] if flip else idx
        for k in range(4):
            out.append(np.ascontiguousarray(np.rot90(base, k)).reshape(-1))
    return np.stack(out).astype(np.int32)


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def build_model(groups):
    import keras
    from keras import layers, ops

    class ToUnit(layers.Layer):
        """uint8 pixels to floats in 0..1 (weightless)."""

        def call(self, x):
            return ops.cast(x, self.compute_dtype) / 255.0

        def compute_output_shape(self, s):
            return s

    class ShiftedPatches(layers.Layer):
        """The view plus 4 diagonal 8 px shifted copies, cut into 64 flattened 16 px patches (weightless)."""

        def call(self, x):
            p = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            parts = [x]
            for dy, dx in ((-SHIFT, -SHIFT), (-SHIFT, SHIFT), (SHIFT, -SHIFT), (SHIFT, SHIFT)):
                parts.append(p[:, SHIFT + dy:SHIFT + dy + VIEW, SHIFT + dx:SHIFT + dx + VIEW, :])
            z = ops.concatenate(parts, axis=-1)
            z = ops.reshape(z, (-1, GRID, PATCH, GRID, PATCH, CHANNELS))
            z = ops.transpose(z, (0, 1, 3, 2, 4, 5))
            return ops.reshape(z, (-1, N_TOK, PATCH * PATCH * CHANNELS))

        def compute_output_shape(self, s):
            return (s[0], N_TOK, PATCH * PATCH * CHANNELS)

    class SelectTokens(layers.Layer):
        """Keep the patches at the given ids (one-hot einsum, weightless)."""

        def call(self, inputs):
            patches, ids = inputs
            sel = ops.one_hot(ids, N_TOK, dtype=patches.dtype)
            return ops.einsum("bkn,bnd->bkd", sel, patches)

        def compute_output_shape(self, shapes):
            ps, ids = shapes
            return (ps[0], ids[1], ps[2])

    class AddPositions(layers.Layer):
        """A learned vector per grid position, looked up at the kept ids."""

        def build(self, shapes):
            tok, _ = shapes
            self.table = self.add_weight(shape=(N_TOK, tok[-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tok, ids = inputs
            sel = ops.one_hot(ids, N_TOK, dtype=tok.dtype)
            pos = ops.einsum("bkn,nd->bkd", sel, ops.cast(self.table, tok.dtype))
            return tok + pos

        def compute_output_shape(self, shapes):
            return shapes[0]

    class MeanTokens(layers.Layer):
        def call(self, x):
            return ops.mean(x, axis=1)

        def compute_output_shape(self, s):
            return (s[0], s[2])

    class GroupSoftmax(layers.Layer):
        """One softmax per question over its answers (weightless)."""

        def __init__(self, groups, **kw):
            super().__init__(**kw)
            self.groups = [tuple(g) for g in groups]

        def call(self, z):
            z = ops.cast(z, "float32")
            return ops.concatenate([ops.softmax(z[:, lo:hi], axis=-1) for lo, hi in self.groups], axis=-1)

        def compute_output_shape(self, s):
            return s

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = ToUnit(name="to_unit")(image)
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
    x = MeanTokens(name="mean_tokens")(x)
    logits = layers.Dense(30, dtype="float32", name="answers")(x)
    out = GroupSoftmax(groups, dtype="float32", name="softmax_per_question")(logits)
    return keras.Model([image, keep], out, name="token_drop_encoder")


def train(ctx):
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    split = ctx.train_split()
    n_rows = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    groups = question_groups(ctx.questions)

    workdir = tempfile.mkdtemp(prefix="views_", dir=cache_dir())
    path = os.path.join(workdir, "views.u8")
    shape = (n_rows, VIEW, VIEW, 3)
    mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=shape)
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, shape))
    order = np.random.default_rng(0).permutation(n_rows)
    chunks = [order[lo:lo + BATCH] for lo in range(0, n_rows, BATCH)]
    filled = pool.imap_unordered(_fill, chunks)

    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    keras.config.set_dtype_policy("mixed_bfloat16")
    model = build_model(groups)

    perms = jnp.asarray(dihedral_perms())
    centre_ids = jnp.asarray(CENTRE_IDS)
    outer_ids = jnp.asarray(OUTER_IDS)
    base_key = jax.random.PRNGKey(0)

    def loss_fn(tv, ntv, x, ids, y):
        pred, ntv2 = model.stateless_call(tv, ntv, [x, ids], training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff ** 2) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv2

    def _step(full, tv, ntv, m, v, t, lr, x, y):
        b = x.shape[0]
        key = jax.random.fold_in(base_key, t)
        k_aug, k_ids = jax.random.split(key)
        d = jax.random.randint(k_aug, (b,), 0, 8)
        idx = perms[d]
        xf = jnp.reshape(x, (b, VIEW * VIEW, 3))
        xf = jax.vmap(lambda img, p: img[p])(xf, idx)
        x = jnp.reshape(xf, (b, VIEW, VIEW, 3))
        if full:
            ids = jnp.broadcast_to(jnp.arange(N_TOK, dtype=jnp.int32), (b, N_TOK))
        else:
            noise = jax.random.uniform(k_ids, (b, OUTER_IDS.shape[0]))
            pick = jnp.argsort(noise, axis=1)[:, :KEEP_OUTER]
            ids = jnp.concatenate([jnp.broadcast_to(centre_ids, (b, CENTRE_IDS.shape[0])), outer_ids[pick]], axis=1)
        y = y.astype(jnp.float32)
        (loss, ntv2), grads = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, x, ids, y)
        tf = t.astype(jnp.float32) + 1.0
        c1 = 1.0 - 0.9 ** tf
        c2 = 1.0 - 0.999 ** tf
        new_tv, new_m, new_v = [], [], []
        for w, g, mo, ve in zip(tv, grads, m, v):
            g = g.astype(jnp.float32)
            mo = 0.9 * mo + 0.1 * g
            ve = 0.999 * ve + 0.001 * g * g
            w = w - lr * WEIGHT_DECAY * w - lr * (mo / c1) / (jnp.sqrt(ve / c2) + 1e-7)
            new_tv.append(w)
            new_m.append(mo)
            new_v.append(ve)
        return new_tv, ntv2, new_m, new_v, loss

    train_step = jax.jit(_step, static_argnums=(0,), donate_argnums=(1, 3, 4))

    S = {
        "tv": [jnp.array(v.value) for v in model.trainable_variables],
        "ntv": [jnp.array(v.value) for v in model.non_trainable_variables],
        "t": 0,
        "pending": None,
    }
    S["m"] = [jnp.zeros_like(w, dtype=jnp.float32) for w in S["tv"]]
    S["v"] = [jnp.zeros_like(w, dtype=jnp.float32) for w in S["tv"]]

    def run_step(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        full = bool(done >= FULL_FROM)
        lr = np.float32(rate(done))
        S["tv"], S["ntv"], S["m"], S["v"], loss = train_step(
            full, S["tv"], S["ntv"], S["m"], S["v"], np.int32(S["t"]), lr, x, y)
        S["t"] += 1
        if S["pending"] is not None:
            ctx.step(BATCH, float(S["pending"]))   # the previous step's loss, read after this step is queued
        S["pending"] = loss

    # --- first pass: decode once into the memmap, train on each full batch as it arrives ---
    complete = False
    try:
        for rows in filled:
            if ctx.time_left() <= stop_before:
                break
            if len(rows) < BATCH:
                continue   # the remainder is only cached
            rows = np.asarray(rows)
            run_step(mm[rows], targets[rows])
        else:
            complete = True
    finally:
        pool.terminate()

    # --- after the pass: sample from a GPU copy of the cache (or CPU threads as a fall-back) ---
    cache = tgt = None
    stop_evt = threading.Event()
    threads = []
    if complete and ctx.time_left() > stop_before:
        sample = None
        try:
            cache = jax.device_put(np.asarray(mm))
            tgt = jax.device_put(targets)

            @jax.jit
            def sample(cache_, tgt_, t):
                key = jax.random.fold_in(jax.random.PRNGKey(1), t)
                rows = jax.random.randint(key, (BATCH,), 0, n_rows)
                return jnp.take(cache_, rows, axis=0), jnp.take(tgt_, rows, axis=0)

            sample(cache, tgt, np.int32(0))
        except Exception:
            cache = tgt = None
            sample = None

        if sample is None:
            q = queue.Queue(maxsize=16)

            def cpu_feed(seed):
                rng = np.random.default_rng(seed)
                while not stop_evt.is_set():
                    rows = np.sort(rng.integers(0, n_rows, BATCH))
                    item = (np.asarray(mm[rows]), targets[rows])
                    while not stop_evt.is_set():
                        try:
                            q.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            pass

            for k in range(5):
                th = threading.Thread(target=cpu_feed, args=(100 + k,), daemon=True)
                th.start()
                threads.append(th)

        while ctx.time_left() > stop_before:
            if sample is not None:
                x, y = sample(cache, tgt, np.int32(S["t"]))
            else:
                x, y = q.get()
            run_step(x, y)

    if S["pending"] is not None:
        ctx.step(BATCH, float(S["pending"]))
        S["pending"] = None

    stop_evt.set()
    for th in threads:
        th.join(timeout=2.0)
    cache = tgt = None
    try:
        del mm
        shutil.rmtree(workdir, ignore_errors=True)
    except Exception:
        pass

    tv, ntv = S["tv"], S["ntv"]
    for var, val in zip(model.trainable_variables, tv):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, ntv):
        var.assign(val)

    @jax.jit
    def infer(tv_, ntv_, x):
        ids = jnp.broadcast_to(jnp.arange(N_TOK, dtype=jnp.int32), (x.shape[0], N_TOK))
        out, _ = model.stateless_call(tv_, ntv_, [x, ids], training=False)
        return out.astype(jnp.float32)

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.uint8)
        n = len(x)
        if n < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.uint8)])
        views = []
        for flip in (False, True):
            base = x[:, :, ::-1] if flip else x
            for k in range(4):
                views.append(np.rot90(base, k, axes=(1, 2)))
        batch = np.ascontiguousarray(np.concatenate(views))
        out = np.asarray(infer(tv, ntv, batch), dtype=np.float64)
        out = out.reshape(8, PREDICT_BATCH, 30).mean(axis=0)[:n]
        return np.clip(out, 0.0, 1.0)

    return {"predict": predict, "model": model}
