"""Token dropping on the GPU-cache pipeline, with the answer posed as one softmax per question.

This file rebuilds the token-dropping file (built on the pipeline of 672b10e2a09a) from its description,
because its source was not shown. It then changes ONE thing: how the answer is posed (CATEGORY "target").

The base, rebuilt:
* First pass: 7 spawn loader processes decode every training image once. Each image is averaged over
  2x2 pixel blocks, and its central 128 px (the central 256 px of the original at half resolution) is
  kept as uint8. The loaders write each view into a numpy memmap and also return the batch. The main
  loop trains on every full batch of 128 as it arrives, and the last partial chunk is only cached.
* After the pass, the loader pool is stopped and the uint8 cache and the targets go to the GPU. A
  jitted sample() draws random rows. If the GPU copy fails, 5 CPU threads feed batches from the memmap.
* Every training step is one jitted function. It applies a random dihedral element to every image as
  a fixed (8, 128*128) index gather. It picks the tokens to keep: for the first 80% of the time, the 16
  central tokens plus 16 of the 48 outer tokens chosen at random per image; after that, all 64. It
  then runs the model through stateless_call and applies AdamW by hand (0.9/0.999, eps 1e-7, decoupled
  weight decay 0.05, warm-up to 5e-4 over 5% of the budget, then a cosine to zero). Batch 128,
  mixed_bfloat16, uint8 input.
* Model: uint8 view -> weightless shifted patch tokens (the view plus 4 copies shifted 8 px
  diagonally, zero padded, 15 bands, 8x8 grid of 16 px patches, 3840 numbers each) -> weightless token
  selection by the keep ids (one-hot einsum) -> LayerNorm -> Dense(192), the one patch projection ->
  a learned (64, 192) position table looked up at the same ids -> 6 pre-norm blocks (3 heads of key
  64, MLP 768 gelu) -> LayerNorm -> mean over tokens -> Dense(30).
* Prediction: all 64 tokens, the 8 dihedral views of each image, the mean over the views, clipped to
  0..1.

The one change: the 30 outputs are read as 10 groups, one per question, with a softmax inside each
group. That softmax is a weightless layer inside the model, so every question's fractions sum to one.
Training keeps the masked mean squared error against the vote fractions of the asked questions. On
the slower pipeline this posing gave 0.1821 against 0.1829 for 30 sigmoids. This file asks whether
the gain carries over to the faster token-dropping base.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "token dropping (16 centre + 16 random outer of 64 tokens for 80% of the time) on the GPU-cache pipeline, answer posed as one softmax per question trained by masked MSE"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "masked mean squared error between the per-question softmax outputs and the vote fractions of asked questions"
FORMULATION_INPUT = "central 256 px at half resolution (128 px uint8 RGB), random dihedral element, view plus 4 copies shifted 8 px diagonally, 8x8 grid of 16 px patches; 16 centre + 16 random outer tokens for 80% of the time, then all 64"
FORMULATION_OUTPUT = "30 logits from the mean of the output tokens read as 10 groups with a softmax inside each question (weightless layer in the model); masked MSE against the vote fractions"
OUTPUT_RULE = "per question the softmax over its answers gives its vote fractions; mean over the 8 dihedral views of the image, clipped to 0..1"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128
PATCH = 16
GRID = VIEW // PATCH          # 8
N_TOKENS = GRID * GRID        # 64
SHIFT = PATCH // 2            # 8 px diagonal shifts
BANDS = 3 * 5                 # view + 4 shifted copies
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
FULL_FROM = 0.8               # share of the budget after which all 64 tokens are kept
N_OUTER_DROP = 16             # outer tokens kept (of 48) while dropping
PREDICT_BATCH = 64
WORKERS = 7
AHEAD = 24
CENTRE_IDS = np.array([r * GRID + c for r in range(2, 6) for c in range(2, 6)], np.int32)
OUTER_IDS = np.array([i for i in range(N_TOKENS) if i not in set(CENTRE_IDS.tolist())], np.int32)


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


# --- loader processes: decode, write into the memmap cache, return the batch ---
_SPLIT = None
_CACHE = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, VIEW, VIEW, 3))


def _load_rows(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return x, _SPLIT.targets[rows]


def pick_dir():
    best, free = None, -1
    for d in (os.getcwd(), tempfile.gettempdir(), os.path.expanduser("~")):
        try:
            if os.access(d, os.W_OK):
                f = shutil.disk_usage(d).free
                if f > free:
                    best, free = d, f
        except OSError:
            pass
    return best


def question_groups(questions):
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


def dihedral_perms():
    """(8, H*W) source indices: image_flat[perm[g]] is dihedral element g of the image."""
    grid = np.arange(VIEW * VIEW).reshape(VIEW, VIEW)
    out = []
    for k in range(4):
        r = np.rot90(grid, k)
        out.append(r.reshape(-1))
        out.append(r[:, ::-1].reshape(-1))
    return np.stack(out).astype(np.int32)


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def build_model(groups):
    import keras
    from keras import layers, ops

    class ShiftedPatches(layers.Layer):
        """Weightless: the view plus 4 diagonally shifted copies, cut into an 8x8 grid of flat patches."""

        def call(self, image):
            x = ops.cast(image, self.compute_dtype) / 255.0
            p = ops.pad(x, [[0, 0], [SHIFT, SHIFT], [SHIFT, SHIFT], [0, 0]])
            parts = [x]
            for dy, dx in ((-SHIFT, -SHIFT), (-SHIFT, SHIFT), (SHIFT, -SHIFT), (SHIFT, SHIFT)):
                parts.append(p[:, SHIFT + dy:SHIFT + dy + VIEW, SHIFT + dx:SHIFT + dx + VIEW, :])
            x = ops.concatenate(parts, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, BANDS))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, N_TOKENS, PATCH * PATCH * BANDS))

    class SelectTokens(layers.Layer):
        """Weightless: keeps the tokens named by the keep ids (one-hot einsum)."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.built = True

        def call(self, tokens, keep):
            onehot = ops.cast(ops.one_hot(keep, N_TOKENS), tokens.dtype)
            return ops.einsum("bkn,bnd->bkd", onehot, tokens)

        def compute_output_shape(self, tokens_shape, keep_shape):
            return (tokens_shape[0], keep_shape[1], tokens_shape[2])

    class AddPositions(layers.Layer):
        """A learned (64, width) table looked up at the keep ids and added to the tokens."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.table = self.add_weight(shape=(N_TOKENS, WIDTH), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))
            self.built = True

        def call(self, tokens, keep):
            onehot = ops.cast(ops.one_hot(keep, N_TOKENS), tokens.dtype)
            return tokens + ops.einsum("bkn,nd->bkd", onehot, ops.cast(self.table, tokens.dtype))

        def compute_output_shape(self, tokens_shape, keep_shape):
            return tokens_shape

    class GroupSoftmax(layers.Layer):
        """Weightless: one softmax inside each question's group of answers."""

        def __init__(self, groups, **kwargs):
            super().__init__(**kwargs)
            self.groups = list(groups)

        def call(self, logits):
            return ops.concatenate([ops.softmax(logits[:, lo:hi], axis=-1) for lo, hi in self.groups], axis=-1)

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    keep = keras.Input((None,), dtype="int32", name="keep")
    x = ShiftedPatches(name="shifted_patch_tokens")(image)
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
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(30, dtype="float32", name="answer_logits")(x)
    out = GroupSoftmax(groups, dtype="float32", name="answers")(x)
    return keras.Model([image, keep], out, name="patch_encoder")


def train(ctx):
    split = ctx.train_split()
    n = len(split)
    groups = question_groups(ctx.questions)
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    tmpdir = tempfile.mkdtemp(prefix="views_", dir=pick_dir())
    path = os.path.join(tmpdir, "views.u8")
    mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))
    order = np.random.default_rng(0).permutation(n)
    chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
    pending = deque()
    submitted = [0]

    def top_up():
        while len(pending) < AHEAD and submitted[0] < len(chunks):
            pending.append(pool.apply_async(_load_rows, (chunks[submitted[0]],)))
            submitted[0] += 1

    top_up()

    import jax
    import jax.numpy as jnp
    import keras

    keras.config.set_dtype_policy("mixed_bfloat16")
    keras.utils.set_random_seed(0)
    model = build_model(groups)

    perms = jnp.asarray(dihedral_perms())
    centre = jnp.asarray(CENTRE_IDS)
    outer = jnp.asarray(OUTER_IDS)
    base_key = jax.random.PRNGKey(0)
    sample_key = jax.random.PRNGKey(1)

    def loss_fn(tv, ntv, img, keep, y):
        pred, ntv2 = model.stateless_call(tv, ntv, [img, keep], training=True)
        pred = pred.astype(jnp.float32)
        mask = jnp.isfinite(y)
        yt = jnp.where(mask, y, 0.0)
        diff = jnp.where(mask, pred - yt, 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv2

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def make_step(n_outer):
        def step_fn(tv, ntv, m, v, x, y, step, lr):
            b = x.shape[0]
            key = jax.random.fold_in(base_key, step)
            k1, k2 = jax.random.split(key)
            g = jax.random.randint(k1, (b,), 0, 8)
            flat = x.reshape(b, VIEW * VIEW, 3)
            img = jax.vmap(lambda a, p: a[p])(flat, perms[g]).reshape(b, VIEW, VIEW, 3)
            if n_outer < len(OUTER_IDS):
                noise = jax.random.uniform(k2, (b, len(OUTER_IDS)))
                sel = jnp.argsort(noise, axis=1)[:, :n_outer]
                keep = jnp.concatenate([jnp.broadcast_to(centre, (b, len(CENTRE_IDS))), outer[sel]], axis=1)
            else:
                keep = jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32), (b, N_TOKENS))
            (loss, ntv2), grads = grad_fn(tv, ntv, img, keep.astype(jnp.int32), y.astype(jnp.float32))
            t = (step + 1).astype(jnp.float32)
            c1 = 1.0 - 0.9 ** t
            c2 = 1.0 - 0.999 ** t
            new_tv, new_m, new_v = [], [], []
            for w, gr, mi, vi in zip(tv, grads, m, v):
                mi = 0.9 * mi + 0.1 * gr
                vi = 0.999 * vi + 0.001 * gr * gr
                upd = (mi / c1) / (jnp.sqrt(vi / c2) + 1e-7)
                w = w - lr * upd - lr * WEIGHT_DECAY * w
                new_tv.append(w)
                new_m.append(mi)
                new_v.append(vi)
            return new_tv, ntv2, new_m, new_v, loss

        return jax.jit(step_fn, donate_argnums=(0, 2, 3))

    drop_step = make_step(N_OUTER_DROP)
    full_step = make_step(len(OUTER_IDS))

    tv0 = [jnp.array(var.value) for var in model.trainable_variables]
    st = {
        "tv": tv0,
        "ntv": [jnp.array(var.value) for var in model.non_trainable_variables],
        "m": [jnp.zeros_like(w) for w in tv0],
        "v": [jnp.zeros_like(w) for w in tv0],
        "step": 0,
        "prev": None,
    }

    def one_step(x, y):
        done = 1.0 - ctx.time_left() / ctx.train_seconds
        fn = full_step if done >= FULL_FROM else drop_step
        st["tv"], st["ntv"], st["m"], st["v"], loss = fn(
            st["tv"], st["ntv"], st["m"], st["v"], x, y, np.int32(st["step"]), np.float32(rate(done)))
        st["step"] += 1
        if st["prev"] is not None:
            ctx.step(BATCH, float(st["prev"]))
        st["prev"] = loss

    # --- first pass: train on the batches as the loaders decode and cache them ---
    complete = True
    while pending:
        if ctx.time_left() <= stop_before:
            complete = False
            break
        x, y = pending.popleft().get()
        top_up()
        if len(x) == BATCH:
            one_step(x, y)
    pool.terminate()

    # --- after the pass: sample from the cache on the GPU (or from CPU threads if that fails) ---
    stop_event = threading.Event()
    if complete and ctx.time_left() > stop_before:
        on_gpu = True
        cache = tdev = None
        try:
            cache = jax.device_put(np.asarray(mm))
            tdev = jax.device_put(np.asarray(split.targets, dtype=np.float32))
            cache.block_until_ready()
            tdev.block_until_ready()
        except Exception:
            on_gpu = False
            cache = tdev = None

        if on_gpu:
            @jax.jit
            def sample(cache_arr, targets_arr, step):
                k = jax.random.fold_in(sample_key, step)
                rows = jax.random.randint(k, (BATCH,), 0, cache_arr.shape[0])
                return jnp.take(cache_arr, rows, axis=0), jnp.take(targets_arr, rows, axis=0)
        else:
            host = np.asarray(mm)
            host_targets = np.asarray(split.targets, dtype=np.float32)
            feed = queue.Queue(maxsize=16)

            def work(seed):
                r = np.random.default_rng(seed)
                while not stop_event.is_set():
                    rows = np.sort(r.integers(0, n, BATCH))
                    item = (np.ascontiguousarray(host[rows]), host_targets[rows])
                    while not stop_event.is_set():
                        try:
                            feed.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            pass

            for s in range(5):
                threading.Thread(target=work, args=(100 + s,), daemon=True).start()

        while ctx.time_left() > stop_before:
            if on_gpu:
                x, y = sample(cache, tdev, np.int32(st["step"]))
            else:
                try:
                    x, y = feed.get(timeout=30)
                except queue.Empty:
                    break
            one_step(x, y)
        stop_event.set()
        del cache, tdev

    if st["prev"] is not None:
        ctx.step(BATCH, float(st["prev"]))
        st["prev"] = None

    for var, val in zip(model.trainable_variables, st["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, st["ntv"]):
        var.assign(val)
    try:
        del mm
        shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception:
        pass

    def tta_forward(tv, ntv, x):
        b = x.shape[0]
        flat = x.reshape(b, VIEW * VIEW, 3)
        views = flat[:, perms, :]                                   # (b, 8, H*W, 3)
        views = jnp.transpose(views, (1, 0, 2, 3)).reshape(8 * b, VIEW, VIEW, 3)
        keep = jnp.broadcast_to(jnp.arange(N_TOKENS, dtype=jnp.int32), (8 * b, N_TOKENS))
        pred, _ = model.stateless_call(tv, ntv, [views, keep], training=False)
        return pred.astype(jnp.float32).reshape(8, b, 30).mean(axis=0)

    forward = jax.jit(tta_forward)
    final_tv = [var.value for var in model.trainable_variables]
    final_ntv = [var.value for var in model.non_trainable_variables]

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.uint8)
        k = len(x)
        if k < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - k,) + x.shape[1:], np.uint8)])
        out = np.asarray(forward(final_tv, final_ntv, x), dtype=np.float64)[:k]
        return np.clip(out, 0.0, 1.0)

    return {"predict": predict, "model": model}
