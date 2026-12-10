"""Token dropping on the GPU-cache pipeline, with the answer posed as one softmax per question.

The source of the best file (token dropping on pipeline 672b10e2a09a) was not shown, so this file rebuilds it
from its description:
* First pass: 7 spawn loader processes decode every image once. Each view is the central 128 px of
  img.reduce(2), which is the central 256 px at half resolution, uint8. Views are cached in a host array,
  and the network trains on every full batch of 128 as it arrives.
* After the pass the cache (about 8.4 GB uint8) and the targets are put on the GPU. A jitted sampler draws
  random rows. If the GPU copy fails, rows are sampled on the host instead.
* Augmentation on the GPU, inside the jitted step: a random element of the dihedral group of the square
  per image, applied as a precomputed (8, H*W) permutation gather.
* Network: uint8 view -> /255 -> weightless shifted patch tokens (the view plus 4 copies shifted 8 px
  diagonally, zero padded, 15 bands, 8x8 grid of 16 px patches, 3840 numbers each) -> weightless token
  selection -> LayerNorm -> Dense(192), the one patch projection -> learned positions looked up at the kept
  ids -> 6 pre-norm blocks (MHA 3 heads, key 64, MLP 768 gelu) -> LayerNorm -> mean over tokens ->
  Dense(30, float32).
* Mixed bfloat16. The step is written by hand: value_and_grad over stateless_call, AdamW (0.9 / 0.999,
  eps 1e-7, decoupled weight decay 0.05), batch 128, warm-up to 5e-4 over 5% of the time, cosine to zero.
* Token dropping: for the first 80% of the time, keep the 16 central tokens plus 16 of the 48 outer tokens,
  drawn at random per image. After that, and at test, keep all 64 tokens.
* Prediction: the mean over the 8 dihedral views.

The ONE change against that base (CATEGORY "target"): the 30 outputs are read as 10 groups, one per
question, and a softmax is taken inside every group as the last, weightless layer of the model. So the
fractions of a question sum to one by construction. The loss stays the masked MSE on the vote fractions,
which is the scored quantity. On the older pipeline this posing gave 0.1821 against 0.1829.
"""

import multiprocessing
import os

import numpy as np

IDEA = "token dropping on the GPU-cache pipeline (rebuilt from its description) with the answer posed as one softmax per question inside the model, trained by masked MSE on the vote fractions"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between the per-question softmax fractions and the vote fractions, over the cells of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB uint8), random dihedral element per view, plus 4 copies shifted 8 px diagonally (15 bands), 8x8 grid of 16 px patches, LayerNorm + linear; first 80% of time 16 central + 16 random outer tokens kept, then all 64; learned positions"
FORMULATION_OUTPUT = "mean of the output tokens -> 30 logits read as 10 groups with one softmax per question inside the model; masked MSE against the vote fractions of asked questions"
OUTPUT_RULE = "per question the softmax over its answers, averaged over the 8 dihedral views with all 64 tokens kept, gives its vote fractions (they sum to one per question)"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH          # 8
N_TOKENS = GRID * GRID        # 64
SHIFT = 8
BANDS = 15                    # 3 bands x (view + 4 shifted copies)
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
EPS = 1e-7
WARMUP = 0.05
KEEP_TOKENS = 32              # 16 central + 16 random outer tokens while dropping
FULL_FROM = 0.8               # share of the budget after which all 64 tokens are kept
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7

CENTRAL_IDS = [r * GRID + c for r in range(2, 6) for c in range(2, 6)]
OUTER_IDS = [i for i in range(N_TOKENS) if i not in CENTRAL_IDS]


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


def dihedral(v, k):
    """Element k (0..7) of the dihedral group of the square applied to an (H, W, ...) array."""
    v = np.rot90(v, k % 4, axes=(0, 1))
    if k >= 4:
        v = v[:, ::-1]
    return v


def dihedral_perms():
    """(8, H*W) int32: output pixel j of transform k takes input pixel perms[k, j]."""
    grid = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW)
    return np.stack([np.ascontiguousarray(dihedral(grid, k)).ravel() for k in range(N_VIEWS)]).astype(np.int32)


# --- loader processes (first pass only) ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_rows(rows):
    return rows, np.stack([view(_SPLIT.image(int(i))) for i in rows])


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def build_model(groups):
    import keras
    from keras import layers, ops

    class ShiftedPatches(layers.Layer):
        """Weightless: view plus 4 diagonally shifted copies, cut into 64 flattened 16 px patches."""

        def call(self, x):
            x = ops.cast(x, self.compute_dtype) / 255.0
            p = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            parts = [x]
            for dy, dx in ((-SHIFT, -SHIFT), (-SHIFT, SHIFT), (SHIFT, -SHIFT), (SHIFT, SHIFT)):
                parts.append(p[:, SHIFT + dy:SHIFT + dy + VIEW, SHIFT + dx:SHIFT + dx + VIEW, :])
            x = ops.concatenate(parts, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, BANDS))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, N_TOKENS, PATCH * PATCH * BANDS))

        def compute_output_shape(self, input_shape):
            return (input_shape[0], N_TOKENS, PATCH * PATCH * BANDS)

    class SelectTokens(layers.Layer):
        """Weightless: keep the tokens at the given ids (one-hot einsum)."""

        def call(self, inputs):
            tokens, keep = inputs
            sel = ops.one_hot(ops.cast(keep, "int32"), N_TOKENS, dtype=tokens.dtype)
            return ops.einsum("bkn,bnd->bkd", sel, tokens)

        def compute_output_shape(self, input_shape):
            tokens_shape, keep_shape = input_shape
            return (tokens_shape[0], keep_shape[1], tokens_shape[2])

    class AddPositions(layers.Layer):
        """A learned (64, width) table looked up at the kept ids and added to the tokens."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_TOKENS, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, keep = inputs
            sel = ops.one_hot(ops.cast(keep, "int32"), N_TOKENS, dtype=tokens.dtype)
            pos = ops.einsum("bkn,nd->bkd", sel, ops.cast(self.table, tokens.dtype))
            return tokens + ops.cast(pos, tokens.dtype)

        def compute_output_shape(self, input_shape):
            return input_shape[0]

    class TokenMean(layers.Layer):
        def call(self, x):
            return ops.mean(x, axis=1)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[2])

    class QuestionSoftmax(layers.Layer):
        """Weightless: one softmax per question over its answers."""

        def __init__(self, groups, **kwargs):
            super().__init__(**kwargs)
            self.groups = [tuple(g) for g in groups]

        def call(self, logits):
            logits = ops.cast(logits, "float32")
            return ops.concatenate([ops.softmax(logits[:, lo:hi], axis=-1) for lo, hi in self.groups], axis=-1)

        def compute_output_shape(self, input_shape):
            return input_shape

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = ShiftedPatches(name="shifted_patch_tokens")(image)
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
    x = TokenMean(name="token_mean")(x)
    x = layers.Dense(30, dtype="float32", name="answers")(x)
    out = QuestionSoftmax(groups, dtype="float32", name="question_softmax")(x)
    return keras.Model([image, keep], out, name="patch_encoder")


def train(ctx):
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    order = np.random.default_rng(0).permutation(n)
    chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
    # start decoding before the heavy imports, so the loaders work while the model is built
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    arriving = pool.imap_unordered(_load_rows, chunks, chunksize=1)
    host = np.empty((n, VIEW, VIEW, 3), np.uint8)

    import jax
    import jax.numpy as jnp
    import keras

    keras.config.set_dtype_policy("mixed_bfloat16")
    keras.utils.set_random_seed(0)
    groups = question_groups(ctx.questions)
    model = build_model(groups)

    perms = jnp.asarray(dihedral_perms())
    central = jnp.asarray(CENTRAL_IDS, jnp.int32)
    outer = jnp.asarray(OUTER_IDS, jnp.int32)

    def loss_fn(tv, ntv, x, keep, y):
        pred, ntv = model.stateless_call(tv, ntv, [x, keep], training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def make_step(n_keep):
        def step(tv, m, v, ntv, x, y, lr, t, seed):
            key = jax.random.fold_in(jax.random.PRNGKey(0), seed)
            k_rot, k_tok = jax.random.split(key)
            b = x.shape[0]
            which = jax.random.randint(k_rot, (b,), 0, N_VIEWS)
            flat = jnp.reshape(x, (b, VIEW * VIEW, 3))
            flat = jax.vmap(lambda img, p: jnp.take(img, p, axis=0))(flat, perms[which])
            x = jnp.reshape(flat, (b, VIEW, VIEW, 3))
            if n_keep < N_TOKENS:
                noise = jax.random.uniform(k_tok, (b, len(OUTER_IDS)))
                pick = jnp.argsort(noise, axis=1)[:, :n_keep - len(CENTRAL_IDS)]
                keep = jnp.concatenate([jnp.broadcast_to(central, (b, len(CENTRAL_IDS))), outer[pick]], axis=1)
            else:
                keep = jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32), (b, N_TOKENS))
            keep = keep.astype(jnp.int32)
            (loss, ntv), g = grad_fn(tv, ntv, x, keep, y)
            c1 = 1.0 - jnp.power(0.9, t)
            c2 = 1.0 - jnp.power(0.999, t)
            new_tv, new_m, new_v = [], [], []
            for w, gw, mw, vw in zip(tv, g, m, v):
                gw = gw.astype(jnp.float32)
                mw = 0.9 * mw + 0.1 * gw
                vw = 0.999 * vw + 0.001 * gw * gw
                w32 = w.astype(jnp.float32)
                w32 = w32 - lr * WEIGHT_DECAY * w32 - lr * (mw / c1) / (jnp.sqrt(vw / c2) + EPS)
                new_tv.append(w32.astype(w.dtype))
                new_m.append(mw)
                new_v.append(vw)
            return loss, new_tv, new_m, new_v, ntv

        return jax.jit(step, donate_argnums=(0, 1, 2))

    steps = {KEEP_TOKENS: make_step(KEEP_TOKENS), N_TOKENS: make_step(N_TOKENS)}

    @jax.jit
    def sample(cache, targ, seed):
        key = jax.random.fold_in(jax.random.PRNGKey(1), seed)
        rows = jax.random.randint(key, (BATCH,), 0, cache.shape[0])
        return jnp.take(cache, rows, axis=0), jnp.take(targ, rows, axis=0)

    tv = [jnp.array(var.value, dtype=jnp.float32) if var.dtype == "float32" else jnp.array(var.value)
          for var in model.trainable_variables]
    ntv = [jnp.array(var.value) for var in model.non_trainable_variables]
    m = [jnp.zeros(w.shape, jnp.float32) for w in tv]
    v = [jnp.zeros(w.shape, jnp.float32) for w in tv]
    state = {"tv": tv, "m": m, "v": v, "ntv": ntv, "count": 0, "prev": None}
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    def do_step(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        n_keep = N_TOKENS if done >= FULL_FROM else KEEP_TOKENS
        c = state["count"]
        loss, state["tv"], state["m"], state["v"], state["ntv"] = steps[n_keep](
            state["tv"], state["m"], state["v"], state["ntv"], x, y,
            np.float32(rate(done)), np.float32(c + 1), np.int32(c))
        state["count"] = c + 1
        if state["prev"] is not None:
            ctx.step(BATCH, float(state["prev"]))   # loss of the previous step, read after this one is queued
        state["prev"] = loss

    # --- first pass: decode, cache, and train on every full batch as it arrives ---
    cached = 0
    try:
        while cached < n:
            wait = ctx.time_left() - stop_before
            if wait <= 0:
                break
            try:
                rows, x = arriving.next(timeout=wait)
            except multiprocessing.TimeoutError:
                break
            except StopIteration:
                break
            host[rows] = x
            cached += len(rows)
            if len(rows) == BATCH:
                do_step(x, targets[rows])
    finally:
        pool.terminate()

    # --- after the pass: sample from the cache, on the GPU if it fits ---
    if cached >= n and ctx.time_left() > stop_before + 5:
        cache_dev = None
        try:
            cache_dev = jax.device_put(host)
            targ_dev = jax.device_put(targets)
            cache_dev.block_until_ready()
            targ_dev.block_until_ready()
        except Exception:
            cache_dev = None
        if cache_dev is not None:
            host = None
            while ctx.time_left() > stop_before:
                x, y = sample(cache_dev, targ_dev, np.int32(state["count"]))
                do_step(x, y)
        else:
            rng = np.random.default_rng(1)
            while ctx.time_left() > stop_before:
                rows = np.sort(rng.integers(0, n, BATCH))
                do_step(host[rows], targets[rows])
    if state["prev"] is not None:
        ctx.step(BATCH, float(state["prev"]))

    for var, val in zip(model.trainable_variables, state["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, state["ntv"]):
        var.assign(val)

    keep_all = np.tile(np.arange(N_TOKENS, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, 1))
    blank = np.zeros((VIEW, VIEW, 3), np.uint8)

    def predict(images):
        base = [view(im) for im in images]
        n_img = len(base)
        base = base + [blank] * (PREDICT_BATCH - n_img)   # one fixed shape: compiled once
        # layout: view k of image i at row k * PREDICT_BATCH + i
        x = np.stack([dihedral(b, k) for k in range(N_VIEWS) for b in base]).astype(np.uint8)
        out = np.asarray(model.predict_on_batch([x, keep_all]), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:n_img], 0.0, 1.0)

    return {"predict": predict, "model": model}
