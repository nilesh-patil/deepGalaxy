"""Best file (5252a732effb) with ONE change (target): the per-answer bin target is a Gaussian-smoothed histogram
(HL-Gauss, arXiv:2403.03950) on a padded support, instead of a two-hot split between the two nearest bins.

* Support: 27 bin centres from -0.15 to 1.15 in steps of 0.05 (the old 21 centres 0..1 plus 3 on each side).
* Training target: for a vote fraction y, the mass of a normal distribution N(y, sigma^2), sigma = 0.0375
  (0.75 of a bin width), that falls into each bin [centre - 0.025, centre + 0.025], renormalised to sum one.
  The padding keeps that Gaussian almost entirely inside the support even at y = 0 or y = 1. So the expected
  value of the target distribution is y itself, with no pull towards 0.5 at the edges. That matters because
  many deep-question fractions are exactly 0 or 1.
* Loss: cross-entropy against that target, averaged over the asked (non-NaN) cells, as before.
* Read-out: unchanged. It takes the expected value over the bin centres, averages over the 8 dihedral views,
  shifts each question to sum to one, then clips to 0..1.

Why: posing the vote fraction as bins already beat MSE (0.1809 against 0.1818). A two-hot target tells
the model that only the two neighbouring bins are right. For a fraction resting on 2 to 6 votes that is far
too sharp. The Gaussian target spreads the mass to neighbouring bins, which gives an ordinal sense of
distance between bins and smoother, lower-variance gradients. In value regression it generally trains
faster and generalises better than two-hot. The tokens, token dropping, encoder, pipeline, optimiser,
schedule and TTA are unchanged. The only extra cost is an output layer of 30 x 27 instead of 30 x 21.
"""

import multiprocessing
import queue
import threading
from functools import partial

import numpy as np

IDEA = "each answer's vote fraction trained against a Gaussian-smoothed histogram (sigma 0.75 bin) on a padded 27-bin support -0.15..1.15 instead of a two-hot target on 21 bins 0..1"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "cross-entropy of a 27-bin softmax per answer (centres -0.15..1.15, step 0.05) against a Gaussian-smoothed histogram of the vote fraction (sigma 0.0375), averaged over the answers of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB uint8) plus 4 diagonal 8 px shifted copies, 8x8 grid of 16 px patches; 16 central + 16 random outer tokens for the first 80% of the time, all 64 after and at test; learned positions"
FORMULATION_OUTPUT = "810 logits from the mean of the output tokens of a 4-block width-256 encoder, read as one 27-bin softmax per answer over values -0.15..1.15; cross-entropy against a Gaussian-smoothed histogram of the vote fraction"
OUTPUT_RULE = "expected value of each answer's bin distribution, averaged over the 8 dihedral views, then shifted per question to sum to one and clipped to 0..1"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH
N_TOKENS = GRID * GRID
SHIFT = 8
CHANNELS = 15
WIDTH = 256
DEPTH = 4
HEADS = 4
MLP_UNITS = 1024
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
FULL_FROM = 0.8
KEEP_OUTER = 16
N_VIEWS = 8
PREDICT_BATCH = 64
WORKERS = 7
CPU_SAMPLERS = 5
REPLAY_MAX = 4
REPLAY_MIN = 32 * BATCH
N_ANSWERS = 30
BIN_STEP = 0.05
N_PAD = 3
N_BINS = 21 + 2 * N_PAD
SIGMA = 0.75 * BIN_STEP

CENTRES = np.array([(i - N_PAD) * BIN_STEP for i in range(N_BINS)], np.float64)
EDGES = np.concatenate([CENTRES - 0.5 * BIN_STEP, [CENTRES[-1] + 0.5 * BIN_STEP]])

CENTRAL = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER = np.array([i for i in range(N_TOKENS) if i not in set(CENTRAL.tolist())], np.int32)


def view(img):
    """Central 256 px of the image at half resolution, (128, 128, 3) uint8."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return np.ascontiguousarray(half[lo:lo + VIEW, lo:lo + VIEW, :3])


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_rows(rows):
    return rows, np.stack([view(_SPLIT.image(int(i))) for i in rows])


def dihedral_perms():
    """(8, H*W) pixel permutations: out_flat = in_flat[perm] is a rotation / flip of the view."""
    idx = np.arange(VIEW * VIEW, dtype=np.int32).reshape(VIEW, VIEW)
    out = []
    for flip in (False, True):
        base = idx[:, ::-1] if flip else idx
        for k in range(4):
            out.append(np.ascontiguousarray(np.rot90(base, k)).reshape(-1))
    return np.stack(out).astype(np.int32)


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


def rate(progress):
    if progress < WARMUP:
        return PEAK_LR * max(progress, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (progress - WARMUP) / (1.0 - WARMUP))))


def build_model(n_outputs, activation):
    import keras
    from keras import layers, ops

    class ShiftedPatches(layers.Layer):
        """The view and 4 diagonally shifted copies (zero padded), cut into 64 flattened 16 px patches."""

        def build(self, input_shape):
            pass

        def call(self, x):
            padded = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            copies = [x]
            for dy, dx in ((0, 0), (0, 2 * SHIFT), (2 * SHIFT, 0), (2 * SHIFT, 2 * SHIFT)):
                copies.append(padded[:, dy:dy + VIEW, dx:dx + VIEW, :])
            z = ops.concatenate(copies, axis=-1)
            z = ops.reshape(z, (-1, GRID, PATCH, GRID, PATCH, CHANNELS))
            z = ops.transpose(z, (0, 1, 3, 2, 4, 5))
            return ops.reshape(z, (-1, N_TOKENS, PATCH * PATCH * CHANNELS))

        def compute_output_shape(self, input_shape):
            return (input_shape[0], N_TOKENS, PATCH * PATCH * CHANNELS)

    class SelectTokens(layers.Layer):
        """Keeps the tokens whose ids are given (one-hot selection, no weights)."""

        def build(self, tokens_shape, keep_shape):
            pass

        def call(self, tokens, keep):
            pick = ops.cast(ops.one_hot(keep, N_TOKENS), tokens.dtype)
            return ops.einsum("bkn,bnd->bkd", pick, tokens)

        def compute_output_shape(self, tokens_shape, keep_shape):
            return (tokens_shape[0], keep_shape[1], tokens_shape[2])

    class AddPositions(layers.Layer):
        """A learned (64, width) table looked up at the kept token ids."""

        def build(self, tokens_shape, keep_shape):
            self.table = self.add_weight(shape=(N_TOKENS, tokens_shape[-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens, keep):
            pick = ops.cast(ops.one_hot(keep, N_TOKENS), tokens.dtype)
            return tokens + ops.einsum("bkn,nd->bkd", pick, ops.cast(self.table, tokens.dtype))

        def compute_output_shape(self, tokens_shape, keep_shape):
            return tokens_shape

    class MeanTokens(layers.Layer):
        def build(self, input_shape):
            pass

        def call(self, x):
            return ops.mean(x, axis=1)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[2])

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = ShiftedPatches(name="shifted_patch_tokens")(x)
    x = SelectTokens(name="select_tokens")(x, keep)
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
    x = MeanTokens(name="mean_tokens")(x)
    out = layers.Dense(n_outputs, activation=activation, dtype="float32", name="answer_bins")(x)
    return keras.Model([image, keep], out, name="patch_encoder")


def train(ctx):
    split = ctx.train_split()
    n_rows = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    order = np.random.default_rng(0).permutation(n_rows)
    chunks = [order[lo:lo + BATCH] for lo in range(0, n_rows, BATCH)]
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    arriving = pool.imap_unordered(_load_rows, chunks)

    import jax
    import jax.numpy as jnp
    import keras

    keras.config.set_dtype_policy("mixed_bfloat16")
    keras.utils.set_random_seed(0)
    groups = question_groups(ctx.questions)
    means = np.asarray(ctx.answer_means, dtype=np.float64)
    support = jnp.asarray(CENTRES, dtype=jnp.float32)
    edges = jnp.asarray(EDGES, dtype=jnp.float32)
    inv_scale = np.float32(1.0 / (SIGMA * np.sqrt(2.0)))

    def done():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    model = build_model(N_ANSWERS * N_BINS, None)

    def expected(z):
        p = jax.nn.softmax(z.reshape(z.shape[0], N_ANSWERS, N_BINS), axis=-1)
        return jnp.einsum("bqn,n->bq", p, support)

    def project(e):
        parts = []
        for lo, hi in groups:
            q = e[:, lo:hi]
            parts.append(q + (1.0 - jnp.sum(q, axis=1, keepdims=True)) / float(hi - lo))
        return jnp.clip(jnp.concatenate(parts, axis=1), 0.0, 1.0)

    def loss_fn(tv, ntv, x, keep, y):
        out, ntv = model.stateless_call(tv, ntv, [x, keep], training=True)
        logits = out.astype(jnp.float32).reshape(out.shape[0], N_ANSWERS, N_BINS)
        logp = jax.nn.log_softmax(logits, axis=-1)
        mask = jnp.isfinite(y)
        y0 = jnp.clip(jnp.where(mask, y, 0.0), 0.0, 1.0)
        cdf = 0.5 * (1.0 + jax.lax.erf((edges[None, None, :] - y0[..., None]) * inv_scale))
        target = cdf[..., 1:] - cdf[..., :-1]
        target = target / jnp.maximum(jnp.sum(target, axis=-1, keepdims=True), 1e-6)
        ce = -jnp.sum(target * logp, axis=-1)
        ce = jnp.where(mask, ce, 0.0)
        return jnp.sum(ce) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0), ntv

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def train_step(tv, m, v, ntv, x, keep, y, lr, t):
        (loss, ntv), g = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, x, keep, y)
        c1 = 1.0 - 0.9 ** t
        c2 = 1.0 - 0.999 ** t
        m = [0.9 * a + 0.1 * b for a, b in zip(m, g)]
        v = [0.999 * a + 0.001 * b * b for a, b in zip(v, g)]
        tv = [w - lr * ((a / c1) / (jnp.sqrt(b / c2) + 1e-7) + WEIGHT_DECAY * w) for w, a, b in zip(tv, m, v)]
        return tv, m, v, ntv, loss

    perms_dev = jnp.asarray(dihedral_perms())

    def augment(key, flat):
        d = jax.random.randint(key, (flat.shape[0],), 0, N_VIEWS)
        flat = jax.vmap(lambda img, p: jnp.take(img, p, axis=0))(flat, perms_dev[d])
        return flat.reshape(flat.shape[0], VIEW, VIEW, 3)

    @jax.jit
    def from_host(i, x):
        key = jax.random.fold_in(jax.random.key(1), i)
        return augment(key, x.reshape(x.shape[0], VIEW * VIEW, 3))

    @jax.jit
    def sample(i, cache, labels):
        k1, k2 = jax.random.split(jax.random.fold_in(jax.random.key(2), i))
        rows = jax.random.randint(k1, (BATCH,), 0, cache.shape[0])
        return augment(k2, jnp.take(cache, rows, axis=0)), jnp.take(labels, rows, axis=0)

    @jax.jit
    def drop_keep(i):
        key = jax.random.fold_in(jax.random.key(3), i)
        noise = jax.random.uniform(key, (BATCH, OUTER.size))
        pick = jnp.argsort(noise, axis=1)[:, :KEEP_OUTER]
        outer = jnp.asarray(OUTER)[pick]
        central = jnp.broadcast_to(jnp.asarray(CENTRAL)[None, :], (BATCH, CENTRAL.size))
        return jnp.concatenate([central, outer], axis=1).astype(jnp.int32)

    @jax.jit
    def infer(tv, ntv, x):
        b = x.shape[0]
        flat = x.reshape(b, VIEW * VIEW, 3)
        views = jnp.take(flat, perms_dev, axis=1)
        views = jnp.swapaxes(views, 0, 1).reshape(N_VIEWS * b, VIEW, VIEW, 3)
        keep = jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32)[None, :], (N_VIEWS * b, N_TOKENS))
        out, _ = model.stateless_call(tv, ntv, [views, keep], training=False)
        e = jnp.mean(expected(out.astype(jnp.float32)).reshape(N_VIEWS, b, -1), axis=0)
        return project(e)

    keep_full = jnp.asarray(np.tile(np.arange(N_TOKENS, dtype=np.int32)[None, :], (BATCH, 1)))
    tv = [jnp.array(w.value) for w in model.trainable_variables]
    ntv = [jnp.array(w.value) for w in model.non_trainable_variables]
    box = {"tv": tv, "m": [jnp.zeros_like(w) for w in tv], "v": [jnp.zeros_like(w) for w in tv],
           "ntv": ntv, "t": 0, "pending": None, "full": False}

    def optimise(x, y):
        progress = done()
        if progress >= FULL_FROM and not box["full"]:
            box["full"] = True
            warm = np.zeros((PREDICT_BATCH, VIEW, VIEW, 3), np.uint8)
            jax.block_until_ready(infer(box["tv"], box["ntv"], warm))
        keep = keep_full if box["full"] else drop_keep(np.uint32(box["t"]))
        box["t"] += 1
        out = train_step(box["tv"], box["m"], box["v"], box["ntv"], x, keep, y,
                         np.float32(rate(progress)), np.float32(box["t"]))
        box["tv"], box["m"], box["v"], box["ntv"], loss = out
        if box["pending"] is not None:
            ctx.step(BATCH, float(box["pending"]))
        box["pending"] = loss

    # first pass: decode once, cache, train on every full fresh batch, and replay cached rows while waiting
    cache = np.empty((n_rows, VIEW * VIEW, 3), np.uint8)
    filled = np.empty(n_rows, np.int64)
    n_filled = 0
    since_fresh = 0
    replay_rng = np.random.default_rng(7)
    stopped = False
    while True:
        if ctx.time_left() <= stop_before:
            stopped = True
            break
        may_replay = n_filled >= REPLAY_MIN and since_fresh < REPLAY_MAX
        try:
            rows, views = arriving.next(timeout=0.0 if may_replay else 1.0)
        except StopIteration:
            break
        except (multiprocessing.TimeoutError, TimeoutError):
            if may_replay:
                pick = np.sort(filled[replay_rng.integers(0, n_filled, BATCH)])
                xb = cache[pick].reshape(BATCH, VIEW, VIEW, 3)
                optimise(from_host(np.uint32(box["t"]), xb), jnp.asarray(targets[pick]))
                since_fresh += 1
            continue
        cache[rows] = views.reshape(len(rows), VIEW * VIEW, 3)
        filled[n_filled:n_filled + len(rows)] = rows
        n_filled += len(rows)
        since_fresh = 0
        if len(rows) == BATCH:
            optimise(from_host(np.uint32(box["t"]), views), jnp.asarray(targets[rows]))
    pool.terminate()

    if not stopped and ctx.time_left() > stop_before + 20:
        on_gpu = False
        try:
            cache_dev = jax.device_put(cache)
            labels_dev = jax.device_put(targets)
            jax.block_until_ready(cache_dev)
            on_gpu = True
        except Exception:
            on_gpu = False
        if on_gpu:
            cache = None
            i = 0
            while ctx.time_left() > stop_before:
                x, y = sample(np.uint32(i), cache_dev, labels_dev)
                i += 1
                optimise(x, y)
        else:
            feed = queue.Queue(maxsize=16)
            halt = threading.Event()

            def producer(seed):
                rng = np.random.default_rng(seed)
                while not halt.is_set():
                    rows = np.sort(rng.integers(0, n_rows, BATCH))
                    item = (cache[rows], targets[rows])
                    while not halt.is_set():
                        try:
                            feed.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            pass

            threads = [threading.Thread(target=producer, args=(s + 10,), daemon=True) for s in range(CPU_SAMPLERS)]
            for th in threads:
                th.start()
            while ctx.time_left() > stop_before:
                try:
                    flat, y = feed.get(timeout=1.0)
                except queue.Empty:
                    continue
                optimise(from_host(np.uint32(box["t"]), flat.reshape(BATCH, VIEW, VIEW, 3)), jnp.asarray(y))
            halt.set()

    if box["pending"] is not None:
        ctx.step(BATCH, float(box["pending"]))
        box["pending"] = None
    for var, val in zip(model.trainable_variables, box["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, box["ntv"]):
        var.assign(val)
    final_tv, final_ntv = box["tv"], box["ntv"]

    def predict(images):
        outs = []
        for lo in range(0, len(images), PREDICT_BATCH):
            part = images[lo:lo + PREDICT_BATCH]
            x = np.stack([view(im) for im in part])
            k = len(x)
            if k < PREDICT_BATCH:
                x = np.concatenate([x, np.zeros((PREDICT_BATCH - k,) + x.shape[1:], np.uint8)])
            outs.append(np.asarray(infer(final_tv, final_ntv, x), dtype=np.float64)[:k])
        out = np.concatenate(outs)
        out = np.where(np.isfinite(out), out, means[None, :])
        return np.clip(out, 0.0, 1.0)

    return {"predict": predict, "model": model}
