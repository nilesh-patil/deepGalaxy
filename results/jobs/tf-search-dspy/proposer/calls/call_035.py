"""Patch dropout on the shifted-patch, GPU-cache pipeline: half the tokens per training step.

What this file changes (ONE thing, the sequence the network sees during training): for the first 75% of
the time budget every training image is cut into its 64 shifted-patch tokens as before, and then a random
half of them (32, drawn afresh per image and per step) is kept; the dropped tokens are removed from the
sequence before the patch projection, so the projection, every attention layer and every MLP run on 32
tokens instead of 64. For the last 25% of the budget, and at test time, all 64 tokens are used, so the
network ends its training on exactly the sequence it is evaluated on. Positions are learned per grid cell
and the kept tokens carry the position code of the cell they came from. The read-out is the mean over the
tokens, which is defined for any number of them.

Why: every gain so far came from pushing more images through the same wall-clock budget, and the network
is short of steps, not overfitting. Running the encoder on visible patches only (arXiv:2111.06377) makes
each step roughly half as expensive, and a random half of a centred galaxy still carries most of what the
volunteers judged; the dropping also acts as a mild regulariser.

Everything else is the pipeline of the current best file (672b10e2a09a), written again here from its
description because its source was not at hand: the central 256 px at half resolution (128 px), concatenated
with 4 copies shifted 8 px diagonally (15 channels), an 8x8 grid of 16 px patches (3840 numbers each), layer
norm, one Dense to width 192, learned positions, 6 pre-norm blocks of width 192 (3 heads, MLP 768), final
layer norm, mean over tokens, 30 sigmoid outputs, masked MSE. AdamW (weight decay 0.05 on matrices),
batch 128, warm-up to 5e-4 over 5% of the budget, cosine to zero. bf16 mixed precision with uint8 input.
The first pass over the training split is decoded by 7 loader processes and trains while it fills a uint8
cache in RAM; the cache is then moved to GPU memory, and batches are drawn, gathered and given a random
dihedral transform (8 exact rot90/flip permutations, per image) inside jitted code. Training steps are a
hand-written AdamW step around model.stateless_call. Test time: mean over the 8 dihedral views.
"""

import multiprocessing
from collections import deque

import numpy as np

IDEA = "patch dropout: train on a random 32 of the 64 shifted-patch tokens (dropped before the projection) for the first 75% of the budget, all 64 for the rest and at test, so a step costs about half"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half res (128 px) plus 4 copies shifted 8 px diagonally, 8x8 grid of 16 px patches, one token each; in training a random 32 of 64 kept for 75% of the budget"
FORMULATION_OUTPUT = "30 independent sigmoid outputs read from the mean of the output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values, averaged over the 8 dihedral views of the image, are the 30 vote fractions; nothing is renormalised"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128             # side of the centre view, in half-resolution pixels
PATCH = 16
GRID = VIEW // PATCH   # 8 patches a side
SHIFT = 8              # diagonal shift of the shifted copies
CHANNELS = 15          # the view and its 4 shifted copies, 3 bands each
NTOK = GRID * GRID     # 64
KEEP = 32              # tokens kept per image while dropping
FULL_FROM = 0.75       # share of the budget after which all 64 tokens are used
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
WORKERS = 7
AHEAD = 32


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))    # 2x2 block average: 212 px
    lo = (half.shape[0] - VIEW) // 2
    return np.ascontiguousarray(half[lo:lo + VIEW, lo:lo + VIEW, :3])


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    return np.stack([view(_SPLIT.image(int(i))) for i in rows]), _SPLIT.targets[rows], rows


def rate(done):
    """Learning rate after the share ``done`` of the time budget: linear warm-up, then a cosine to zero."""
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return float(PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP)))))


def build_models():
    """Two functional graphs over the SAME layers: one on all 64 tokens, one on a selected subset."""
    import keras
    from keras import layers, ops

    class ShiftedPatches(layers.Layer):
        """Weightless: uint8 view -> (B, 64, 3840) flattened patches of the view and its 4 diagonal shifts."""

        def call(self, image):
            x = ops.cast(image, self.compute_dtype) / 255.0
            p = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            parts = [x]
            for dy, dx in ((-SHIFT, -SHIFT), (-SHIFT, SHIFT), (SHIFT, -SHIFT), (SHIFT, SHIFT)):
                parts.append(p[:, SHIFT + dy:SHIFT + dy + VIEW, SHIFT + dx:SHIFT + dx + VIEW, :])
            x = ops.concatenate(parts, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, CHANNELS))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, NTOK, PATCH * PATCH * CHANNELS))

    class TokenSelect(layers.Layer):
        """Weightless: per-image random noise -> one-hot rows (B, KEEP, 64) picking the KEEP lowest-noise cells."""

        def call(self, noise):
            idx = ops.argsort(noise, axis=-1)[:, :KEEP]
            return ops.cast(ops.one_hot(idx, NTOK), self.compute_dtype)

    class GatherTokens(layers.Layer):
        """Weightless: keep the selected tokens (an exact selection written as a product with one-hot rows)."""

        def call(self, inputs):
            tokens, sel = inputs
            return ops.einsum("bkn,bnd->bkd", ops.cast(sel, tokens.dtype), tokens)

    class AddPositions(layers.Layer):
        """One learned vector per grid cell; with a selection, each kept token gets the vector of its cell."""

        def build(self, shape):
            self.table = self.add_weight(shape=(NTOK, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            if isinstance(inputs, (list, tuple)):
                tokens, sel = inputs
                pos = ops.einsum("bkn,nd->bkd", ops.cast(sel, tokens.dtype), ops.cast(self.table, tokens.dtype))
                return tokens + pos
            return inputs + ops.cast(self.table, inputs.dtype)[None]

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    noise = keras.Input((NTOK,), dtype="float32", name="noise")

    patch_norm = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")
    projection = layers.Dense(WIDTH, name="patch_projection")   # the one linear map of every flattened patch
    positions = AddPositions(name="positions")
    blocks = []
    for b in range(DEPTH):
        blocks.append((layers.LayerNormalization(epsilon=1e-6, name=f"ln_a{b}"),
                       layers.MultiHeadAttention(num_heads=HEADS, key_dim=WIDTH // HEADS, name=f"mha{b}"),
                       layers.LayerNormalization(epsilon=1e-6, name=f"ln_m{b}"),
                       layers.Dense(MLP_UNITS, activation="gelu", name=f"mlp_in{b}"),
                       layers.Dense(WIDTH, name=f"mlp_out{b}")))
    final_norm = layers.LayerNormalization(epsilon=1e-6, name="final_norm")
    head = layers.Dense(30, activation="sigmoid", dtype="float32", name="answers")

    def trunk(x):
        for ln_a, mha, ln_m, mlp_in, mlp_out in blocks:
            h = ln_a(x)
            x = layers.Add()([x, mha(h, h)])
            h = mlp_out(mlp_in(ln_m(x)))
            x = layers.Add()([x, h])
        return head(layers.GlobalAveragePooling1D()(final_norm(x)))   # mean over the tokens

    patches = ShiftedPatches(name="shifted_patches")(image)
    full_out = trunk(positions(projection(patch_norm(patches))))
    full = keras.Model(image, full_out, name="shifted_patch_encoder")

    sel = TokenSelect(dtype="float32", name="token_select")(noise)
    kept = GatherTokens(name="gather_tokens")([patches, sel])
    drop_out = trunk(positions([projection(patch_norm(kept)), sel]))
    dropped = keras.Model([image, noise], drop_out, name="shifted_patch_encoder_dropped")
    return full, dropped


def train(ctx):
    import keras
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    keras.utils.set_random_seed(0)
    import jax
    import jax.numpy as jnp

    split = ctx.train_split()
    n = len(split)
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    order = np.random.default_rng(0).permutation(n)
    chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
    pending = deque()
    nxt = 0
    while len(pending) < AHEAD and nxt < len(chunks):
        pending.append(pool.apply_async(_load_batch, (chunks[nxt],)))
        nxt += 1

    full, dropped = build_models()
    canon = list(full.trainable_variables)
    where = {id(v): j for j, v in enumerate(canon)}
    assert len(dropped.trainable_variables) == len(canon)
    drop_order = [where[id(v)] for v in dropped.trainable_variables]
    full_order = list(range(len(canon)))
    ntv_full = [v.value for v in full.non_trainable_variables]
    ntv_drop = [v.value for v in dropped.non_trainable_variables]
    decay = [len(v.shape) >= 2 for v in canon]
    base_key = jax.random.key(0)

    def dihedral(x, key):
        f = jax.random.bernoulli(key, 0.5, (3, x.shape[0]))
        x = jnp.where(f[0][:, None, None, None], x[:, ::-1], x)
        x = jnp.where(f[1][:, None, None, None], x[:, :, ::-1], x)
        return jnp.where(f[2][:, None, None, None], jnp.swapaxes(x, 1, 2), x)

    def make_step(model, ord_, ntv, drop):
        def loss_fn(tv, x, y, key):
            vals = [tv[j] for j in ord_]
            if drop:
                noise = jax.random.uniform(key, (x.shape[0], NTOK), jnp.float32)
                out, _ = model.stateless_call(vals, ntv, [x, noise], training=True)
            else:
                out, _ = model.stateless_call(vals, ntv, x, training=True)
            out = out.astype(jnp.float32)
            mask = jnp.isfinite(y)
            d = jnp.where(mask, out - jnp.where(mask, y, 0.0), 0.0)
            return jnp.sum(d * d) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)

        def step(state, x, y, i, lr):
            tv, mu, nu, t = state
            k_aug, k_drop = jax.random.split(jax.random.fold_in(base_key, i))
            x = dihedral(x, k_aug)
            loss, grads = jax.value_and_grad(loss_fn)(tv, x, y, k_drop)
            t = t + 1
            tf = t.astype(jnp.float32)
            c1 = 1.0 - 0.9 ** tf
            c2 = 1.0 - 0.999 ** tf
            new_tv, new_mu, new_nu = [], [], []
            for p, g, m, v, dec in zip(tv, grads, mu, nu, decay):
                g = g.astype(jnp.float32)
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                upd = (m / c1) / (jnp.sqrt(v / c2) + 1e-8)
                if dec:
                    upd = upd + WEIGHT_DECAY * p
                new_tv.append(p - lr * upd)
                new_mu.append(m)
                new_nu.append(v)
            return (new_tv, new_mu, new_nu, t), loss

        return jax.jit(step, donate_argnums=(0,))

    step_drop = make_step(dropped, drop_order, ntv_drop, True)
    step_full = make_step(full, full_order, ntv_full, False)

    @jax.jit
    def sample(cache, targets, i):
        idx = jax.random.randint(jax.random.fold_in(jax.random.key(1), i), (BATCH,), 0, cache.shape[0])
        return cache[idx], targets[idx]

    tv0 = [jnp.array(v.value, dtype=jnp.float32) for v in canon]
    state = (tv0, [jnp.zeros_like(p) for p in tv0], [jnp.zeros_like(p) for p in tv0], jnp.zeros((), jnp.int32))

    cache = np.empty((n, VIEW, VIEW, 3), np.uint8)
    cache_dev = None
    targets_dev = None
    pool_alive = True
    stop_before = 40 if ctx.train_seconds >= 300 else 25   # kept back for the predict compile and the return
    i = 0
    prev = None
    while ctx.time_left() > stop_before:
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        if cache_dev is None:
            if not pending:   # first pass complete: the whole split is in the RAM cache
                pool.terminate()
                pool_alive = False
                cache_dev = jax.device_put(cache)
                targets_dev = jax.device_put(np.asarray(split.targets, np.float32))
                cache_dev.block_until_ready()
                del cache
                continue
            xb, yb, rows = pending.popleft().get()
            if nxt < len(chunks):
                pending.append(pool.apply_async(_load_batch, (chunks[nxt],)))
                nxt += 1
            cache[rows] = xb
            if len(rows) < BATCH:   # the short last chunk only fills the cache
                continue
            yb = np.asarray(yb, np.float32)
        else:
            xb, yb = sample(cache_dev, targets_dev, i)
        stepper = step_full if done >= FULL_FROM else step_drop
        state, loss = stepper(state, xb, yb, i, rate(done))
        i += 1
        if prev is not None:
            ctx.step(BATCH, float(prev))   # the previous step's loss: the device stays one step ahead
        prev = loss
    if prev is not None:
        ctx.step(BATCH, float(prev))
    if pool_alive:
        pool.terminate()

    tv = state[0]
    for v, val in zip(canon, tv):
        v.assign(val)
    fwd = jax.jit(lambda w, x: full.stateless_call(w, ntv_full, x, training=False)[0])

    def predict(images):
        x = np.stack([view(im) for im in images])
        k = len(x)
        if k < PREDICT_BATCH:   # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - k,) + x.shape[1:], np.uint8)])
        views = []
        for r in range(4):
            rot = np.rot90(x, r, axes=(1, 2))
            views.append(rot)
            views.append(rot[:, :, ::-1])
        xx = np.ascontiguousarray(np.concatenate(views))   # 8 dihedral views, (512, 128, 128, 3) uint8
        out = np.asarray(fwd(tv, xx), dtype=np.float64).reshape(8, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k], 0.0, 1.0)

    # compile the prediction step now, inside the budget, so the first real call is fast
    predict([_blank()])
    return {"predict": predict, "model": full}


def _blank():
    from PIL import Image
    return Image.new("RGB", (424, 424))
