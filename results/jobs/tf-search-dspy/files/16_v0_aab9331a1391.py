"""Best file (00b243ff07e7) with ONE change (recipe): after the first pass, every jitted call runs 8 optimiser
steps.

Why: at 32-64 tokens and batch 128, a step takes about 9 ms on the GPU. In the GPU phase each step made
four host round trips, one each for sample(), drop_keep(), train_step() and the float() read of the
previous loss, plus Python work for the schedule and the clock. The table shows that throughput set every
gain so far.

What changes: in the GPU phase one jitted call does SCAN = 8 optimiser steps with jax.lax.scan. Each step
draws rows from the GPU cache, applies a random dihedral element, draws the kept token ids, computes the
gradient and applies the same hand-written AdamW. The weights and moments are donated. The learning rate is
the schedule's value at the start of the call; 8 steps are well under 0.1 s. The 8 losses are read after the
next call has been queued, and ctx.step is called once per optimiser step. The 64-token phase from 80% of
the time is a second variant of the same fused call (static flag).

Everything else is unchanged: the first pass with replay, the tokens, model, loss, schedule shape and
8-view TTA. If the cache cannot go to the GPU, the CPU fallback still uses the per-step path.
"""

import multiprocessing
import queue
import threading
from functools import partial

import numpy as np

IDEA = "GPU phase runs 8 optimiser steps per jitted call (lax.scan over sampling, dihedral augmentation, token dropping, gradient and AdamW) to remove per-step host dispatch and sync"
CATEGORY = "recipe"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error between per-question softmax probabilities and the vote fractions, over the answers of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px RGB uint8) plus 4 diagonal 8 px shifted copies, 8x8 grid of 16 px patches; 16 central + 16 random outer tokens for the first 80% of the time, all 64 after and at test; learned positions"
FORMULATION_OUTPUT = "30 logits from the mean of the output tokens of a 4-block width-256 encoder, read as 10 groups with one softmax per question; masked MSE against the vote fractions of asked questions"
OUTPUT_RULE = "per question the softmax over its answers gives its vote fractions, averaged over the 8 dihedral views of the image"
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
SCAN = 8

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
    out = layers.Dense(n_outputs, activation=activation, dtype="float32", name="answers")(x)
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

    def done():
        return 1.0 - ctx.time_left() / ctx.train_seconds

    model = build_model(30, None)

    def post(z):
        return jnp.concatenate([jax.nn.softmax(z[:, lo:hi], axis=-1) for lo, hi in groups], axis=-1)

    def loss_fn(tv, ntv, x, keep, y):
        out, ntv = model.stateless_call(tv, ntv, [x, keep], training=True)
        pred = post(out.astype(jnp.float32))
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        return jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0), ntv

    def adamw(tv, m, v, g, lr, t):
        c1 = 1.0 - 0.9 ** t
        c2 = 1.0 - 0.999 ** t
        m = [0.9 * a + 0.1 * b for a, b in zip(m, g)]
        v = [0.999 * a + 0.001 * b * b for a, b in zip(v, g)]
        tv = [w - lr * ((a / c1) / (jnp.sqrt(b / c2) + 1e-7) + WEIGHT_DECAY * w) for w, a, b in zip(tv, m, v)]
        return tv, m, v

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def train_step(tv, m, v, ntv, x, keep, y, lr, t):
        (loss, ntv), g = jax.value_and_grad(loss_fn, has_aux=True)(tv, ntv, x, keep, y)
        tv, m, v = adamw(tv, m, v, g, lr, t)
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

    def sample_rows(i, cache, labels):
        k1, k2 = jax.random.split(jax.random.fold_in(jax.random.key(2), i))
        rows = jax.random.randint(k1, (BATCH,), 0, cache.shape[0])
        return augment(k2, jnp.take(cache, rows, axis=0)), jnp.take(labels, rows, axis=0)

    def keep_ids(i):
        key = jax.random.fold_in(jax.random.key(3), i)
        noise = jax.random.uniform(key, (BATCH, OUTER.size))
        pick = jnp.argsort(noise, axis=1)[:, :KEEP_OUTER]
        outer = jnp.asarray(OUTER)[pick]
        central = jnp.broadcast_to(jnp.asarray(CENTRAL)[None, :], (BATCH, CENTRAL.size))
        return jnp.concatenate([central, outer], axis=1).astype(jnp.int32)

    drop_keep = jax.jit(keep_ids)
    keep_full_np = np.tile(np.arange(N_TOKENS, dtype=np.int32)[None, :], (BATCH, 1))
    keep_full = jnp.asarray(keep_full_np)

    @partial(jax.jit, donate_argnums=(0, 1, 2), static_argnums=(9,))
    def multi_step(tv, m, v, ntv, cache, labels, i0, lr, t0, full):
        def body(carry, k):
            tv_, m_, v_, ntv_ = carry
            i = i0 + k
            x, y = sample_rows(i, cache, labels)
            keep = jnp.asarray(keep_full_np) if full else keep_ids(i)
            (loss, ntv_), g = jax.value_and_grad(loss_fn, has_aux=True)(tv_, ntv_, x, keep, y)
            tv_, m_, v_ = adamw(tv_, m_, v_, g, lr, t0 + (k + 1).astype(jnp.float32))
            return (tv_, m_, v_, ntv_), loss

        (tv, m, v, ntv), losses = jax.lax.scan(body, (tv, m, v, ntv), jnp.arange(SCAN, dtype=jnp.uint32))
        return tv, m, v, ntv, losses

    @jax.jit
    def infer(tv, ntv, x):
        b = x.shape[0]
        flat = x.reshape(b, VIEW * VIEW, 3)
        views = jnp.take(flat, perms_dev, axis=1)
        views = jnp.swapaxes(views, 0, 1).reshape(N_VIEWS * b, VIEW, VIEW, 3)
        keep = jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32)[None, :], (N_VIEWS * b, N_TOKENS))
        out, _ = model.stateless_call(tv, ntv, [views, keep], training=False)
        return jnp.mean(post(out.astype(jnp.float32)).reshape(N_VIEWS, b, -1), axis=0)

    tv = [jnp.array(w.value) for w in model.trainable_variables]
    ntv = [jnp.array(w.value) for w in model.non_trainable_variables]
    box = {"tv": tv, "m": [jnp.zeros_like(w) for w in tv], "v": [jnp.zeros_like(w) for w in tv],
           "ntv": ntv, "t": 0, "pending": None, "full": False}

    def go_full_if_due(progress):
        if progress >= FULL_FROM and not box["full"]:
            box["full"] = True
            warm = np.zeros((PREDICT_BATCH, VIEW, VIEW, 3), np.uint8)
            jax.block_until_ready(infer(box["tv"], box["ntv"], warm))

    def optimise(x, y):
        progress = done()
        go_full_if_due(progress)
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
            if box["pending"] is not None:
                ctx.step(BATCH, float(box["pending"]))
                box["pending"] = None
            i = 0
            waiting = None
            while ctx.time_left() > stop_before:
                progress = done()
                go_full_if_due(progress)
                out = multi_step(box["tv"], box["m"], box["v"], box["ntv"], cache_dev, labels_dev,
                                 np.uint32(i), np.float32(rate(progress)), np.float32(box["t"]), box["full"])
                box["tv"], box["m"], box["v"], box["ntv"], losses = out
                box["t"] += SCAN
                i += SCAN
                if waiting is not None:
                    for value in np.asarray(waiting):
                        ctx.step(BATCH, float(value))
                waiting = losses
            if waiting is not None:
                for value in np.asarray(waiting):
                    ctx.step(BATCH, float(value))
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
