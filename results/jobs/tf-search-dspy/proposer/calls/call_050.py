"""Token dropping in training, on the GPU-cache shifted-patch file.

Note on the base: the source of 672b10e2a09a was not shown to this proposer. This file rebuilds that pipeline
from its description:
  * the first pass is decoded by spawn-started loader processes, and every 128 px view is written into a uint8
    array held in GPU memory;
  * training batches are then sampled and augmented inside one jitted step;
  * a hand-written AdamW step uses model.stateless_call;
  * bf16 mixed precision with the uint8 images cast inside the model;
  * shifted patch tokens (arXiv:2112.13492): the 128 px view concatenated with 4 copies shifted 8 px
    diagonally gives 15 channels, cut into an 8x8 grid of 16 px patches (3840 numbers each), then a
    LayerNorm, then ONE Dense to width 192;
  * 6 pre-norm blocks, a mean over the tokens, 30 sigmoids, masked MSE;
  * random dihedral augmentation, and the mean over the 8 dihedral views at test.

The ONE change, tokenisation: only part of the sequence is used in training. Every result so far says the
network is short of optimiser steps; throughput is what has paid. The GPU now sets the speed, and almost all
of its work (the patch projection, the MLPs, the attention projections) grows linearly with the token count.
So for the first 80% of the time budget only 32 of the 64 tokens enter the network:
  * the 16 tokens of the central 4x4 patches, always (the galaxy itself; this set is unchanged by the
    dihedral transforms);
  * 16 of the 48 outer tokens, chosen at random per image and per step (mostly sky and the outskirts).
The positions of the kept tokens are gathered from the learned position table, so each token still knows
where it is. This works like masked-autoencoder-style encoding on visible tokens only (arXiv:2111.06377 and
its token-dropping follow-ups), but trained on the labels directly. For the last 20% of the time and at
test, all 64 tokens are used, so the network adapts to the full sequence before it is scored. Each step is
roughly half the cost, and random outer tokens act as a regulariser. The 64-token step is compiled lazily
when the switch happens.
"""

import multiprocessing
from collections import deque

import numpy as np

IDEA = "GPU-cache shifted-patch file with token dropping in training: the 16 central patch tokens always kept plus 16 random of the 48 outer ones (32 of 64), all 64 tokens in the last 20% of the time and at test"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px), random dihedral transform, concatenated with 4 copies shifted 8 px diagonally, 8x8 grid of 16 px patches (64 tokens); until 80% of the time only 32 enter: the 16 central and 16 random outer ones"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "all 64 tokens; the 30 sigmoid values averaged over the 8 dihedral views (4 rotations x flip) of the image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
NPIX = VIEW * VIEW
PATCH = 16
GRID = VIEW // PATCH
N_TOK = GRID * GRID
SHIFT = 8
CH = 15
PATCH_DIM = PATCH * PATCH * CH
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
PREDICT_BATCH = 64
N_VIEWS = 8
WORKERS = 7
KEEP_OUTER = 16
FULL_FROM = 0.8
CORE_IDX = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER_IDX = np.array([i for i in range(N_TOK) if i not in set(CORE_IDX.tolist())], np.int32)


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


def dihedral_perms():
    """(8, NPIX) source pixel index for every output pixel of each dihedral element."""
    idx = np.arange(NPIX, dtype=np.int32).reshape(VIEW, VIEW, 1)
    return np.stack([np.ascontiguousarray(dihedral(idx, k))[..., 0].reshape(-1) for k in range(N_VIEWS)])


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load(rows):
    return rows, np.stack([view(_SPLIT.image(int(i))) for i in rows])


def build_model():
    import keras
    from keras import layers, ops

    class ShiftedPatchTokens(layers.Layer):
        """Weightless: image plus 4 diagonally shifted copies, cut into 16 px patches, the kept ones gathered."""

        def call(self, image, keep):
            x = ops.cast(image, "float32") / 255.0
            b = ops.shape(x)[0]
            p = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            parts = [x]
            for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                y0 = SHIFT + dy * SHIFT
                x0 = SHIFT + dx * SHIFT
                parts.append(p[:, y0:y0 + VIEW, x0:x0 + VIEW, :])
            x = ops.concatenate(parts, axis=-1)
            x = ops.reshape(x, (b, GRID, PATCH, GRID, PATCH, CH))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            x = ops.reshape(x, (b * N_TOK, PATCH_DIM))
            k = ops.shape(keep)[1]
            flat = ops.reshape(keep + ops.arange(b, dtype="int32")[:, None] * N_TOK, (-1,))
            x = ops.take(x, flat, axis=0)
            return ops.reshape(x, (b, k, PATCH_DIM))

        def compute_output_shape(self, image_shape, keep_shape):
            return (image_shape[0], keep_shape[1], PATCH_DIM)

    class AddPositions(layers.Layer):
        """One learned vector per grid position; the rows of the kept tokens are gathered and added."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.table = self.add_weight(shape=(N_TOK, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, x, keep):
            return x + ops.cast(ops.take(self.table, keep, axis=0), x.dtype)

        def compute_output_shape(self, x_shape, keep_shape):
            return x_shape

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = ShiftedPatchTokens(dtype="float32", name="shifted_patches")(image, keep)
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
    out = layers.Dense(30, activation="sigmoid", dtype="float32", name="answers")(x)
    return keras.Model([image, keep], out, name="dropped_token_encoder")


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras
    import jax
    import jax.numpy as jnp

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
    pending = deque()
    nxt = 0
    while len(pending) < 24 and nxt < len(chunks):
        pending.append(pool.apply_async(_load, (chunks[nxt],)))
        nxt += 1

    model = build_model()
    tv = [v.value for v in model.trainable_variables]
    ntv = [v.value for v in model.non_trainable_variables]
    m_state = [jnp.zeros_like(a) for a in tv]
    v_state = [jnp.zeros_like(a) for a in tv]
    buf = jnp.zeros((n, VIEW, VIEW, 3), jnp.uint8)
    tgt = jnp.asarray(targets)
    perms = jnp.asarray(dihedral_perms())
    core = jnp.asarray(CORE_IDX)
    outer = jnp.asarray(OUTER_IDX)

    def loss_fn(tv_, ntv_, x, keep, y):
        pred, _ = model.stateless_call(tv_, ntv_, [x, keep], training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        return jnp.sum(diff ** 2) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)

    def make_step(full):
        def step(tv_, m_, v_, ntv_, t, lr, key, rows, buf_, tgt_):
            k_aug, k_keep, key_next = jax.random.split(key, 3)
            x = buf_[rows]
            ks = jax.random.randint(k_aug, (BATCH,), 0, N_VIEWS)
            src = perms[ks] + (jnp.arange(BATCH, dtype=jnp.int32) * NPIX)[:, None]
            x = x.reshape(BATCH * NPIX, 3)[src.reshape(-1)].reshape(BATCH, VIEW, VIEW, 3)
            y = tgt_[rows]
            if full:
                keep = jnp.broadcast_to(jnp.arange(N_TOK, dtype=jnp.int32), (BATCH, N_TOK))
            else:
                pick = jnp.argsort(jax.random.uniform(k_keep, (BATCH, len(OUTER_IDX))), axis=1)[:, :KEEP_OUTER]
                keep = jnp.concatenate([jnp.broadcast_to(core, (BATCH, len(CORE_IDX))), outer[pick]], axis=1)
            loss, grads = jax.value_and_grad(loss_fn)(tv_, ntv_, x, keep, y)
            t1 = t + 1.0
            bc1 = 1.0 - jnp.power(BETA1, t1)
            bc2 = 1.0 - jnp.power(BETA2, t1)
            new_p, new_m, new_v = [], [], []
            for p, g, mi, vi in zip(tv_, grads, m_, v_):
                g = g.astype(jnp.float32)
                mi = BETA1 * mi + (1.0 - BETA1) * g
                vi = BETA2 * vi + (1.0 - BETA2) * g * g
                p = p - lr * WEIGHT_DECAY * p
                p = p - lr * (mi / bc1) / (jnp.sqrt(vi / bc2) + EPS)
                new_p.append(p)
                new_m.append(mi)
                new_v.append(vi)
            return new_p, new_m, new_v, loss, key_next

        return jax.jit(step, donate_argnums=(0, 1, 2))

    step_small = make_step(False)
    step_full = make_step(True)
    write = jax.jit(lambda b, r, x: b.at[r].set(x), donate_argnums=0)

    state = {"t": 0, "prev": None, "key": jax.random.PRNGKey(0)}

    def run(rows, cache):
        nonlocal tv, m_state, v_state
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        fn = step_full if done >= FULL_FROM else step_small
        tv, m_state, v_state, loss, state["key"] = fn(
            tv, m_state, v_state, ntv, np.float32(state["t"]), np.float32(rate(done)),
            state["key"], rows, cache, tgt)
        state["t"] += 1
        if state["prev"] is not None:
            ctx.step(BATCH, float(state["prev"]))   # the previous step's loss, so the GPU queue stays full
        state["prev"] = loss

    seen = []
    try:
        # --- first pass: decode every image once into the GPU cache, train on each batch as it arrives ---
        while ctx.time_left() > stop_before and pending:
            rows, x = pending.popleft().get()
            if nxt < len(chunks):
                pending.append(pool.apply_async(_load, (chunks[nxt],)))
                nxt += 1
            rows = np.asarray(rows, dtype=np.int32)
            if len(rows) < BATCH:   # pad the remainder so one shape is compiled
                extra = BATCH - len(rows)
                rows = np.concatenate([rows, np.repeat(rows[-1:], extra)])
                x = np.concatenate([x, np.repeat(x[-1:], extra, axis=0)])
            buf = write(buf, rows, x)
            seen.append(rows)
            run(rows, buf)
    finally:
        pool.terminate()
        pool.join()

    # --- after that: random batches drawn from the cached rows, sampled and augmented on the GPU ---
    if seen:
        filled = np.unique(np.concatenate(seen)).astype(np.int32)
        while ctx.time_left() > stop_before:
            run(filled[rng.integers(0, len(filled), size=BATCH)], buf)
    if state["prev"] is not None:
        ctx.step(BATCH, float(state["prev"]))
    jax.block_until_ready(tv)

    for var, val in zip(model.trainable_variables, tv):
        var.assign(val)
    del buf
    tv_final = [v.value for v in model.trainable_variables]
    ntv_final = [v.value for v in model.non_trainable_variables]
    infer = jax.jit(lambda a, b, x, keep: model.stateless_call(a, b, [x, keep], training=False)[0])
    keep_all = np.ascontiguousarray(
        np.broadcast_to(np.arange(N_TOK, dtype=np.int32), (N_VIEWS * PREDICT_BATCH, N_TOK)))
    blank = np.zeros((VIEW, VIEW, 3), np.uint8)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        base = base + [blank] * (PREDICT_BATCH - k_imgs)
        x = np.stack([dihedral(v, k) for k in range(N_VIEWS) for v in base]).astype(np.uint8)
        out = np.asarray(infer(tv_final, ntv_final, x, keep_all), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
