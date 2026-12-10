"""Token dropping, with the answer posed as one softmax per question (trained by masked MSE).

This file was rebuilt from the written description of the current best pipeline (672b10e2a09a plus its
token dropping), because that file's source was not shown. It changes ONE thing against that file: the
TARGET. Earlier 1200 s results put a per-question softmax trained with masked MSE slightly ahead of the
30 sigmoids (0.1821 vs 0.1829), and that change costs nothing per image.

Pipeline (rebuilt, unchanged in kind):
* First pass: 7 spawn loader processes decode every image once (img.reduce(2), central 128 px, uint8) in
  shuffled batches of 128. The main process stores each view in a host cache and trains on each full batch
  as it arrives. A short remainder is only cached.
* After the pass the cache (about 8.4 GB uint8) and the targets go to the GPU. A jitted sampler draws random
  rows. If the GPU copy fails, CPU sampler threads feed a queue instead.
* In the jitted training step, a random dihedral element per image is applied as a precomputed pixel
  permutation gather. Token dropping is done there too: for the first 80% of the time, the 16 central tokens
  (rows and columns 2..5 of the 8x8 grid) plus 16 of the 48 outer tokens chosen at random per image; after
  that, all 64.
* Model: uint8 view -> weightless shifted patch tokens (the view plus 4 copies shifted 8 px diagonally, zero
  padded, 15 channels, 8x8 grid of 16 px patches, 3840 numbers) -> weightless token selection -> LayerNorm ->
  Dense(192) patch projection -> learned positions looked up at the kept ids -> 6 pre-norm blocks (MHA with 3
  heads of key size 64, MLP 768 gelu) -> LayerNorm -> mean over tokens -> Dense(30) logits.
* Recipe: mixed bfloat16; a hand-written AdamW (0.9 / 0.999, eps 1e-7, decoupled weight decay 0.05); batch
  128; warm-up to 5e-4 over 5% of the time budget, then a cosine to 0; the loss read one step late.
* Prediction: the mean over the 8 dihedral views.

What changed (the target): the 30 logits are turned into fractions by a softmax within each of the 10
questions, so each question's fractions sum to 1 as the real vote fractions do. The training loss is still
masked MSE on those fractions, the same quantity the score measures. The output bias starts at the log of
the mean training fraction of each answer, so training starts from the mean predictor.
"""

import multiprocessing
import queue
import threading
from collections import deque

import numpy as np

IDEA = "token dropping (16 central + 16 random outer tokens for the first 80% of the time) with the answer posed as one softmax per question, trained by masked MSE"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between per-question softmax fractions and the vote fractions, over the answers of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB uint8) plus 4 copies shifted 8 px diagonally, 8x8 grid of 16 px patches, learned positions; 32 of 64 tokens kept for the first 80% of training, all 64 after and at test"
FORMULATION_OUTPUT = "30 logits from the mean of the output tokens, a softmax within each of the 10 questions (bias started at log mean fractions); masked MSE against the vote fractions"
OUTPUT_RULE = "the per-question softmax probabilities are the 30 vote fractions, averaged over 8 dihedral views and clipped to 0..1"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH          # 8
N_TOK = GRID * GRID           # 64
SHIFT = PATCH // 2            # 8 px diagonal shifts
CHANNELS = 15                 # the view plus 4 shifted copies, 3 bands each
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
FULL_FROM = 0.8               # share of the budget after which all 64 tokens are kept
KEEP_OUTER = 16
PREDICT_BATCH = 64
WORKERS = 7
AHEAD = 24

CENTRAL_IDS = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER_IDS = np.array([i for i in range(N_TOK) if i not in set(CENTRAL_IDS.tolist())], np.int32)


def view(img):
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load(rows):
    return np.stack([view(_SPLIT.image(int(i))) for i in rows])


def dihedral_perms():
    base = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW)
    out = []
    for k in range(4):
        r = np.rot90(base, k)
        out.append(r.ravel())
        out.append(np.fliplr(r).ravel())
    return np.stack(out).astype(np.int32)


def dihedral_views_np(x):
    out = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        out.append(r)
        out.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(out, axis=0))


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def build_model(group_sizes):
    import keras
    from keras import layers, ops

    class ShiftedPatches(layers.Layer):
        """Weightless: the view plus 4 diagonally shifted copies, cut into 16 px patches (3840 numbers each)."""

        def call(self, x):
            x = ops.cast(ops.cast(x, "float32") / 255.0, self.compute_dtype)
            p = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            copies = [x]
            for dy, dx in ((SHIFT, SHIFT), (SHIFT, -SHIFT), (-SHIFT, SHIFT), (-SHIFT, -SHIFT)):
                copies.append(p[:, SHIFT + dy:SHIFT + dy + VIEW, SHIFT + dx:SHIFT + dx + VIEW, :])
            x = ops.concatenate(copies, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, CHANNELS))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, N_TOK, PATCH * PATCH * CHANNELS))

        def compute_output_shape(self, shape):
            return (shape[0], N_TOK, PATCH * PATCH * CHANNELS)

    class SelectTokens(layers.Layer):
        """Weightless: keep the tokens at the given ids (one-hot einsum)."""

        def call(self, inputs):
            tokens, ids = inputs
            sel = ops.one_hot(ids, N_TOK, dtype=tokens.dtype)
            return ops.einsum("bkn,bnd->bkd", sel, tokens)

        def compute_output_shape(self, shapes):
            t, i = shapes
            return (t[0], i[1], t[2])

    class AddPositions(layers.Layer):
        """A learned vector per grid position, looked up at the kept ids and added."""

        def build(self, shapes):
            self.table = self.add_weight(shape=(N_TOK, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, inputs):
            tokens, ids = inputs
            return tokens + ops.cast(ops.take(self.table, ids, axis=0), tokens.dtype)

        def compute_output_shape(self, shapes):
            return shapes[0]

    class QuestionSoftmax(layers.Layer):
        """Weightless: a softmax within each question's block of answers."""

        def __init__(self, sizes, **kw):
            super().__init__(**kw)
            self.sizes = list(sizes)

        def call(self, logits):
            parts, lo = [], 0
            for s in self.sizes:
                parts.append(ops.softmax(logits[:, lo:lo + s], axis=-1))
                lo += s
            return ops.concatenate(parts, axis=-1)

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
    x = layers.GlobalAveragePooling1D()(x)
    logits = layers.Dense(30, dtype="float32", name="answer_logits")(x)
    out = QuestionSoftmax(group_sizes, dtype="float32", name="answers")(logits)
    return keras.Model([image, keep], out, name="patch_encoder")


def train(ctx):
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))

    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    keras.config.set_dtype_policy("mixed_bfloat16")

    group_sizes = [len(a) for a in ctx.questions.values()]
    assert sum(group_sizes) == 30
    model = build_model(group_sizes)
    means = np.asarray(ctx.answer_means, np.float32)
    model.get_layer("answer_logits").bias.assign(np.log(np.clip(means, 1e-4, None)).astype(np.float32))

    stop_before = 15 if ctx.train_seconds >= 300 else 5
    n = len(split)
    targets = np.asarray(split.targets, np.float32)

    perms = jnp.asarray(dihedral_perms())
    central = jnp.asarray(CENTRAL_IDS)
    outer = jnp.asarray(OUTER_IDS)
    base_key = jax.random.PRNGKey(0)
    sample_key = jax.random.PRNGKey(1)

    def loss_fn(tv, ntv, x, ids, y):
        pred, ntv2 = model.stateless_call(tv, ntv, [x, ids], training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        yz = jnp.where(mask, y, 0.0)
        d = jnp.where(mask, pred - yz, 0.0)
        loss = jnp.sum(d * d) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv2

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def train_step(tv, ntv, m, v, x, y, it, lr, n_keep):
        key = jax.random.fold_in(base_key, it)
        k1, k2 = jax.random.split(key)
        b = x.shape[0]
        d = jax.random.randint(k1, (b,), 0, 8)
        idx = perms[d]                                          # (B, H*W)
        xf = jnp.reshape(x, (b, VIEW * VIEW, 3))
        xf = xf[jnp.arange(b)[:, None], idx]
        x = jnp.reshape(xf, (b, VIEW, VIEW, 3))
        if n_keep < N_TOK:
            noise = jax.random.uniform(k2, (b, OUTER_IDS.shape[0]))
            sel = jnp.argsort(noise, axis=1)[:, :KEEP_OUTER]
            ids = jnp.concatenate([jnp.broadcast_to(central, (b, central.shape[0])), outer[sel]], axis=1)
        else:
            ids = jnp.broadcast_to(jnp.arange(N_TOK, dtype=jnp.int32), (b, N_TOK))
        ids = ids.astype(jnp.int32)
        (loss, ntv), g = grad_fn(tv, ntv, x, ids, y)
        t = (it + 1).astype(jnp.float32) if hasattr(it, "astype") else jnp.float32(it + 1)
        bc1 = 1.0 - jnp.power(0.9, t)
        bc2 = 1.0 - jnp.power(0.999, t)
        new_tv, new_m, new_v = [], [], []
        for w, gi, mi, vi in zip(tv, g, m, v):
            gi = gi.astype(jnp.float32)
            mi = 0.9 * mi + 0.1 * gi
            vi = 0.999 * vi + 0.001 * gi * gi
            upd = (mi / bc1) / (jnp.sqrt(vi / bc2) + 1e-7)
            w = w - lr * WEIGHT_DECAY * w - lr * upd
            new_tv.append(w)
            new_m.append(mi)
            new_v.append(vi)
        return new_tv, ntv, new_m, new_v, loss

    step = jax.jit(train_step, static_argnums=(8,), donate_argnums=(0, 2, 3))

    state = {
        "tv": [jnp.asarray(var.value) for var in model.trainable_variables],
        "ntv": [jnp.asarray(var.value) for var in model.non_trainable_variables],
        "it": 0,
        "prev": None,
    }
    state["m"] = [jnp.zeros_like(w, dtype=jnp.float32) for w in state["tv"]]
    state["v"] = [jnp.zeros_like(w, dtype=jnp.float32) for w in state["tv"]]

    def do_step(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        n_keep = KEEP_OUTER + len(CENTRAL_IDS) if done < FULL_FROM else N_TOK
        tv, ntv, m, v, loss = step(state["tv"], state["ntv"], state["m"], state["v"], x, y,
                                   jnp.int32(state["it"]), float(rate(done)), n_keep)
        state.update(tv=tv, ntv=ntv, m=m, v=v)
        state["it"] += 1
        if state["prev"] is not None:
            ctx.step(state["prev"][1], float(state["prev"][0]))
        state["prev"] = (loss, int(x.shape[0]))

    # --- first pass: decode once, cache, train on full batches as they arrive ---
    cache = np.empty((n, VIEW, VIEW, 3), np.uint8)
    order = np.random.default_rng(0).permutation(n)
    chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
    pending = deque()
    ci = 0
    pass_done = False
    while ctx.time_left() > stop_before:
        while len(pending) < AHEAD and ci < len(chunks):
            pending.append((chunks[ci], pool.apply_async(_load, (chunks[ci],))))
            ci += 1
        if not pending:
            pass_done = True
            break
        rows, res = pending.popleft()
        views = res.get()
        cache[rows] = views
        if len(rows) == BATCH:
            do_step(views, targets[rows])
    pool.terminate()

    # --- after the pass: random batches from the cache, on the GPU if it fits ---
    if pass_done and ctx.time_left() > stop_before:
        next_batch = None
        stop_event = None
        try:
            cache_d = jax.device_put(cache)
            targ_d = jax.device_put(targets)
            cache_d.block_until_ready()

            def sample(c, t, it):
                rows = jax.random.randint(jax.random.fold_in(sample_key, it), (BATCH,), 0, c.shape[0])
                return jnp.take(c, rows, axis=0), jnp.take(t, rows, axis=0)

            sample_j = jax.jit(sample)

            def next_batch():
                return sample_j(cache_d, targ_d, jnp.int32(state["it"]))

            del cache
        except Exception:
            q = queue.Queue(maxsize=16)
            stop_event = threading.Event()

            def work(seed):
                rng = np.random.default_rng(seed)
                while not stop_event.is_set():
                    rows = np.sort(rng.integers(0, n, BATCH))
                    item = (cache[rows], targets[rows])
                    while not stop_event.is_set():
                        try:
                            q.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            pass

            for s in range(5):
                threading.Thread(target=work, args=(100 + s,), daemon=True).start()

            def next_batch():
                return q.get()

        while ctx.time_left() > stop_before:
            x, y = next_batch()
            do_step(x, y)
        if stop_event is not None:
            stop_event.set()

    if state["prev"] is not None:
        ctx.step(state["prev"][1], float(state["prev"][0]))
        state["prev"] = None

    tv, ntv = state["tv"], state["ntv"]
    for var, val in zip(model.trainable_variables, tv):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, ntv):
        var.assign(val)

    fwd = jax.jit(lambda tv_, ntv_, x, ids: model.stateless_call(tv_, ntv_, [x, ids], training=False)[0])
    ids_pred = np.tile(np.arange(N_TOK, dtype=np.int32), (8 * PREDICT_BATCH, 1))

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.uint8)
        k = len(x)
        if k < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - k,) + x.shape[1:], np.uint8)])
        xs = dihedral_views_np(x)
        out = np.asarray(fwd(tv, ntv, xs, ids_pred), dtype=np.float64)
        out = out.reshape(8, PREDICT_BATCH, 30).mean(axis=0)[:k]
        return np.clip(out, 0.0, 1.0)

    return {"predict": predict, "model": model}
