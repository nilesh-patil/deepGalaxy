"""Best file (00b243ff07e7) with ONE change (tokenisation): a multi-scale (foveated) sequence of 28 tokens
replaces the 64-token grid and its token dropping.

The 128 px cached view (central 256 px at half resolution) becomes:
* 16 fine tokens: the central 64x64 view pixels as a 4x4 grid of 16 px shifted patch tokens. These are the
  view plus 4 copies shifted 8 px diagonally, 15 channels, exactly as before. They are identical to the 16
  central tokens of the old grid.
* 12 coarse tokens: the whole view is 2x2 block averaged to 64 px with plain array ops (reshape + mean, no
  weights). It is cut into a 4x4 grid of 16 px shifted patch tokens (shift 8 coarse px). The 4 central cells,
  which are covered by the fine tokens, are left out.
Both scales give 16*16*15 = 3840 numbers per token, so ONE Dense patch projection embeds all 28. A learned
(28, width) position table follows.

Why: token dropping (32 of 64 tokens for 80% of the time) gained because steps got cheaper, but each step
saw only a random third of the outskirts at full detail. This sequence is shorter still (28) and covers the
whole view at every step and at test. The detail is kept where the galaxy is: the centre, which is invariant
under the dihedral augmentation. There is also no switch to a 64-token phase, so one compile fewer.
Everything else is unchanged: the first pass with replay, the GPU cache with jitted dihedral sampling, the
4x256 encoder, per-question softmax with masked MSE, hand-written AdamW, the schedule and the 8-view TTA.
"""

import multiprocessing
import queue
import threading
from functools import partial

import numpy as np

IDEA = "multi-scale tokens: 16 fine 16 px shifted patch tokens on the central 64 px plus 12 coarse tokens from the 2x2-averaged view outskirts, 28 tokens always, replacing the 64-token grid with token dropping"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between per-question softmax probabilities and the vote fractions, over the answers of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB uint8); centre 64 px as 16 fine 16 px shifted patch tokens plus the 2x2-averaged view as a 4x4 grid of 16 px shifted patch tokens minus its 4 central cells (12); 28 tokens, one Dense projection, learned positions"
FORMULATION_OUTPUT = "30 logits from the mean of the 28 output tokens of a 4-block width-256 encoder, read as 10 groups with one softmax per question; masked MSE against the vote fractions of asked questions"
OUTPUT_RULE = "per question the softmax over its answers gives its vote fractions, averaged over the 8 dihedral views of the image"
TOKENS_PER_IMAGE = 28
SEQUENCE_LENGTH = 28

VIEW = 128
PATCH = 16
SHIFT = 8
CHANNELS = 15
FINE_LO = 32
FINE = 64
FINE_GRID = 4
COARSE = 64
COARSE_GRID = 4
COARSE_SHIFT = 8
N_FINE = FINE_GRID * FINE_GRID
OUTER_C = np.array([r * COARSE_GRID + c for r in range(COARSE_GRID) for c in range(COARSE_GRID)
                    if not (1 <= r <= 2 and 1 <= c <= 2)], np.int32)
N_TOKENS = N_FINE + int(OUTER_C.size)
TOKEN_DIM = PATCH * PATCH * CHANNELS
WIDTH = 256
DEPTH = 4
HEADS = 4
MLP_UNITS = 1024
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
WARM_FROM = 0.8
N_VIEWS = 8
PREDICT_BATCH = 64
WORKERS = 7
CPU_SAMPLERS = 5
REPLAY_MAX = 4
REPLAY_MIN = 32 * BATCH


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

    def to_patches(z, grid):
        z = ops.reshape(z, (-1, grid, PATCH, grid, PATCH, CHANNELS))
        z = ops.transpose(z, (0, 1, 3, 2, 4, 5))
        return ops.reshape(z, (-1, grid * grid, TOKEN_DIM))

    class MultiScalePatches(layers.Layer):
        """16 fine shifted patch tokens of the centre plus 12 coarse ones of the 2x2-averaged outskirts."""

        def build(self, input_shape):
            pass

        def call(self, x):
            hi = FINE_LO + FINE
            copies = [x[:, FINE_LO:hi, FINE_LO:hi, :]]
            for dy, dx in ((-SHIFT, -SHIFT), (-SHIFT, SHIFT), (SHIFT, -SHIFT), (SHIFT, SHIFT)):
                copies.append(x[:, FINE_LO + dy:hi + dy, FINE_LO + dx:hi + dx, :])
            fine = to_patches(ops.concatenate(copies, axis=-1), FINE_GRID)
            c = ops.reshape(x, (-1, COARSE, 2, COARSE, 2, 3))
            c = ops.cast(ops.mean(c, axis=(2, 4)), x.dtype)
            padded = ops.pad(c, [[0, 0], [COARSE_SHIFT, COARSE_SHIFT], [COARSE_SHIFT, COARSE_SHIFT], [0, 0]])
            copies = [c]
            s2 = 2 * COARSE_SHIFT
            for dy, dx in ((0, 0), (0, s2), (s2, 0), (s2, s2)):
                copies.append(padded[:, dy:dy + COARSE, dx:dx + COARSE, :])
            coarse = to_patches(ops.concatenate(copies, axis=-1), COARSE_GRID)
            coarse = ops.take(coarse, OUTER_C, axis=1)
            return ops.concatenate([fine, ops.cast(coarse, fine.dtype)], axis=1)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], N_TOKENS, TOKEN_DIM)

    class LearnedPositions(layers.Layer):
        """A learned (28, width) table added to the tokens."""

        def build(self, input_shape):
            self.table = self.add_weight(shape=(N_TOKENS, input_shape[-1]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, x):
            return x + ops.cast(self.table, x.dtype)[None, :, :]

        def compute_output_shape(self, input_shape):
            return input_shape

    class MeanTokens(layers.Layer):
        def build(self, input_shape):
            pass

        def call(self, x):
            return ops.mean(x, axis=1)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[2])

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = MultiScalePatches(name="multiscale_patch_tokens")(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
    x = LearnedPositions(name="positions")(x)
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
    out = layers.Dense(n_outputs, activation=activation, dtype="float32", name="answers")(x)
    return keras.Model(image, out, name="multiscale_encoder")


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

    def done():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    model = build_model(30, None)

    def post(z):
        return jnp.concatenate([jax.nn.softmax(z[:, lo:hi], axis=-1) for lo, hi in groups], axis=-1)

    def loss_fn(tv, ntv, x, y):
        out, ntv = model.stateless_call(tv, ntv, x, training=True)
        pred = post(out.astype(jnp.float32))
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        return jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0), ntv

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def train_step(tv, m, v, ntv, x, y, lr, t):
        (loss, ntv), g = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, x, y)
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
    def infer(tv, ntv, x):
        b = x.shape[0]
        flat = x.reshape(b, VIEW * VIEW, 3)
        views = jnp.take(flat, perms_dev, axis=1)
        views = jnp.swapaxes(views, 0, 1).reshape(N_VIEWS * b, VIEW, VIEW, 3)
        out, _ = model.stateless_call(tv, ntv, views, training=False)
        return jnp.mean(post(out.astype(jnp.float32)).reshape(N_VIEWS, b, -1), axis=0)

    tv = [jnp.array(w.value) for w in model.trainable_variables]
    ntv = [jnp.array(w.value) for w in model.non_trainable_variables]
    box = {"tv": tv, "m": [jnp.zeros_like(w) for w in tv], "v": [jnp.zeros_like(w) for w in tv],
           "ntv": ntv, "t": 0, "pending": None, "warm": False}

    def optimise(x, y):
        progress = done()
        if progress >= WARM_FROM and not box["warm"]:
            box["warm"] = True
            warm = np.zeros((PREDICT_BATCH, VIEW, VIEW, 3), np.uint8)
            jax.block_until_ready(infer(box["tv"], box["ntv"], warm))
        box["t"] += 1
        out = train_step(box["tv"], box["m"], box["v"], box["ntv"], x, y,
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
