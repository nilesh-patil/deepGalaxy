"""The best file (candidate 672b10e2a09a: shifted patch tokens, bf16, uint8 view cache on the GPU, jitted
sample-augment-train step) with ONE change to the tokenisation: the galaxy is resampled onto a log-polar grid
centred on the image centre before it is cut into tokens.

The network, the shifted-patch idea (one linear projection of a patch concatenated with 4 half-patch diagonal
shifts), the answer (30 sigmoids, masked MSE), the schedule, the GPU pipeline and the 8-view test-time mean are
unchanged. The sequence is still 64 tokens of 16x16 samples from a 128x128 uint8 view.

Why: every image is centred on its galaxy, and the galaxy has no preferred orientation. On a Cartesian grid a
transformer without locality priors has to learn every orientation of every structure separately, and the
dihedral augmentation shows only 8 of them. On a polar grid (rows = radius, columns = angle) a rotation of the
galaxy about its centre is a cyclic shift along the angle axis. Random rotations by any of 128 angles are then
exact and nearly free, and the augmentation covers the full circle. The radial axis follows
r = r0 (exp(c u) - 1): close to linear near the core, logarithmic further out. A logarithmic spiral arm becomes
an almost straight band whose slope is its winding, which bears on the worst questions (spiral winding, arm
count). Roundness becomes a cos(2 theta) pattern of the edge radius along a row. The bulge occupies whole
lower rows instead of a few central tokens. The resolution follows the light: fine at the core (where bulge
size and shape are judged), about half-resolution at mid radii, coarser in the outskirts.

What changes:
  * view(): one sparse resampling matrix (bilinear, 2x2 supersampled per output sample, built once per process
    with scipy) maps the full 424 px image to a 128 (radius, 0.4..176 px) x 128 (angle) RGB uint8 image. Patch
    rows cover r = 0-7, 7-15, 15-27, 27-43, 43-63, 63-91, 91-128 and 128-176 px. This is plain array
    arithmetic on the CPU, not a trained layer.
  * augmentation: a random cyclic shift of 0..127 angle bins (rotation by a multiple of 2.8 deg) and a random
    reversal of the angle axis (mirror), on the GPU; the same in numpy for the first pass.
  * the shifted copies wrap around along the angle axis (the circle is closed) and are zero-filled along the
    radius.
  * test time: mean over 4 rotations (0, 40, 72 and 104 bins) x mirror = 8 views.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque
from functools import partial

import numpy as np

IDEA = "log-polar tokens centred on the galaxy (rows = radius, columns = angle) so a rotation is a cyclic shift along the sequence's angle axis: random continuous rotations as exact augmentation, spirals become near-straight bands, the core is sampled finely"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "the full-resolution image resampled (bilinear, 2x2 supersampled) onto a 128 radius x 128 angle grid centred on the image centre, radius r = 20(9.8^u - 1) px for u in 0..1 (0.4 to 176 px), RGB pixel/255; random cyclic shift along angle (rotation) and angle reversal (mirror) in training; concatenated with 4 copies shifted 8 samples along the diagonals (wrapping in angle, zero in radius; 15 channels), cut into 8 radius x 8 angle patches of 16x16; each flattened 3840-number patch is layer-normalised and linearly embedded, learned positions"
FORMULATION_OUTPUT = "30 independent sigmoid outputs (one per answer) read from the mean of the 64 output tokens; masked MSE against the vote fractions"
OUTPUT_RULE = "the 30 sigmoid values averaged over 8 views (4 rotations = cyclic shifts of 0, 40, 72, 104 angle bins, x mirror) of the polar image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

POLAR_R = 128
POLAR_T = 128
VIEW = 128
R0 = 20.0
RMAX = 176.0
SUB = 2
PATCH = 16
GRID = VIEW // PATCH
SHIFT = PATCH // 2
N_COPIES = 5
PATCH_DIM = PATCH * PATCH * 3 * N_COPIES
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
BETA_1 = 0.9
BETA_2 = 0.999
ADAM_EPS = 1e-7
WARMUP = 0.05
PREDICT_BATCH = 64
TTA_SHIFTS = (0, 40, 72, 104)
N_VIEWS = 2 * len(TTA_SHIFTS)
WORKERS = 7
SAMPLER_THREADS = 5

_MAPS = {}


def polar_map(h, w):
    """Sparse (POLAR_R*POLAR_T, h*w) matrix: bilinear, 2x2-supersampled resampling onto the polar grid."""
    m = _MAPS.get((h, w))
    if m is not None:
        return m
    from scipy import sparse

    nr, nt = POLAR_R * SUB, POLAR_T * SUB
    u = (np.arange(nr) + 0.5) / nr
    r = R0 * ((1.0 + RMAX / R0) ** u - 1.0)
    t = 2.0 * np.pi * (np.arange(nt) + 0.5) / nt
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    xs = cx + r[:, None] * np.cos(t)[None, :]
    ys = cy - r[:, None] * np.sin(t)[None, :]
    xs = np.clip(xs, 0.0, w - 1.001)
    ys = np.clip(ys, 0.0, h - 1.001)
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = xs - x0
    fy = ys - y0
    out = (np.arange(nr) // SUB)[:, None] * POLAR_T + (np.arange(nt) // SUB)[None, :]
    out = np.broadcast_to(out, xs.shape).ravel()
    rows, cols, vals = [], [], []
    for dy, dx, wgt in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx),
                        (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        rows.append(out)
        cols.append(((y0 + dy) * w + (x0 + dx)).ravel())
        vals.append((wgt / (SUB * SUB)).ravel())
    m = sparse.csr_matrix(
        (np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
        shape=(POLAR_R * POLAR_T, h * w))
    _MAPS[(h, w)] = m
    return m


def view(img):
    """One image resampled onto the (radius, angle) grid as a (128, 128, 3) uint8 array."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    a = np.asarray(img)
    h, w = a.shape[:2]
    flat = a.reshape(h * w, 3).astype(np.float32)
    out = np.asarray(polar_map(h, w) @ flat)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8).reshape(POLAR_R, POLAR_T, 3)


def turn(x, shifts, flips):
    """(B, R, T, C): image b rotated by shifts[b] angle bins, mirrored (angle reversed) where flips[b]."""
    a = np.arange(POLAR_T)
    sign = np.where(flips, -1, 1)
    idx = (shifts[:, None] + sign[:, None] * a[None, :]) % POLAR_T
    idx = np.broadcast_to(idx[:, None, :, None], x.shape)
    return np.take_along_axis(x, idx, axis=2)


def augment(x, rng):
    """A random rotation (any of 128 angles) and a random mirror for every image of a batch."""
    shifts = rng.integers(0, POLAR_T, size=len(x))
    flips = rng.integers(0, 2, size=len(x)).astype(bool)
    return np.ascontiguousarray(turn(x, shifts, flips))


def cache_path(nbytes):
    """A new file in the first writable place with room for the cache."""
    for d in (os.getcwd(), tempfile.gettempdir(), "/var/tmp"):
        try:
            if os.access(d, os.W_OK) and shutil.disk_usage(d).free > nbytes + (2 << 30):
                fd, path = tempfile.mkstemp(suffix=".views", dir=d)
                os.close(fd)
                return path
        except OSError:
            continue
    raise RuntimeError("no room for the view cache")


_SPLIT = None
_CACHE = None


def _init_worker(split, path, n):
    global _SPLIT, _CACHE
    _SPLIT = split
    _CACHE = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, VIEW, VIEW, 3))


def _load_and_store(rows):
    x = np.stack([view(_SPLIT.image(int(i))) for i in rows])
    _CACHE[rows] = x
    return rows, x


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers, ops

    class CyclicShiftedPatches(layers.Layer):
        """Polar image + 4 diagonal half-patch shifts (wrapping along angle, zero along radius), cut into
        flattened 16x16 patches. No weights."""

        def call(self, image):
            s, rr, tt = SHIFT, POLAR_R, POLAR_T
            p = ops.pad(image, [[0, 0], [s, s], [0, 0], [0, 0]])
            p = ops.concatenate([p[:, :, tt - s:, :], p, p[:, :, :s, :]], axis=2)
            copies = [
                p[:, s:s + rr, s:s + tt, :],
                p[:, 0:rr, 0:tt, :],
                p[:, 0:rr, 2 * s:2 * s + tt, :],
                p[:, 2 * s:2 * s + rr, 0:tt, :],
                p[:, 2 * s:2 * s + rr, 2 * s:2 * s + tt, :],
            ]
            x = ops.concatenate(copies, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, 3 * N_COPIES))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, GRID * GRID, PATCH_DIM))

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((VIEW, VIEW, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = CyclicShiftedPatches(name="cyclic_shifted_patches")(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
    x = AddPositions(name="positions")(x)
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
    out = layers.Dense(n_outputs, activation=output_activation, dtype="float32", name="answers")(x)
    return keras.Model(image, out, name="polar_patch_encoder")


def masked_mse(y_true, y_pred):
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import jax
    import jax.numpy as jnp
    import keras

    keras.config.set_dtype_policy("mixed_bfloat16")
    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    path = cache_path(n * VIEW * VIEW * 3)
    cache = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, VIEW, VIEW, 3))
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split, path, n))

    model = build_encoder(30, "sigmoid")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY), loss=masked_mse)
    stop_before = 15 if ctx.train_seconds >= 300 else 5
    dev = jax.devices()[0]

    state = {
        "tv": [jax.device_put(np.asarray(v.value, dtype=np.float32), dev) for v in model.trainable_variables],
        "ntv": [jax.device_put(np.asarray(v.value), dev) for v in model.non_trainable_variables],
    }
    state["mom"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["sec"] = [jax.device_put(np.zeros(w.shape, np.float32), dev) for w in state["tv"]]
    state["count"] = jax.device_put(np.zeros((), np.float32), dev)

    def loss_fn(tv, ntv, x, y):
        pred, ntv_new = model.stateless_call(tv, ntv, x, training=True)
        pred = jnp.asarray(pred, jnp.float32)
        mask = jnp.isfinite(y)
        diff = jnp.where(mask, pred - jnp.where(mask, y, 0.0), 0.0)
        loss = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
        return loss, ntv_new

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    @partial(jax.jit, donate_argnums=(0, 2, 3))
    def train_step(tv, ntv, mom, sec, count, lr, x, y):
        (loss, ntv_new), grads = grad_fn(tv, ntv, x, y)
        count = count + 1.0
        c1 = 1.0 - BETA_1 ** count
        c2 = 1.0 - BETA_2 ** count
        new_tv, new_mom, new_sec = [], [], []
        for w, g, m, s in zip(tv, grads, mom, sec):
            g = g.astype(jnp.float32)
            m = BETA_1 * m + (1.0 - BETA_1) * g
            s = BETA_2 * s + (1.0 - BETA_2) * g * g
            w = w - lr * WEIGHT_DECAY * w
            w = w - lr * (m / c1) / (jnp.sqrt(s / c2) + ADAM_EPS)
            new_tv.append(w)
            new_mom.append(m)
            new_sec.append(s)
        return new_tv, ntv_new, new_mom, new_sec, count, loss

    def turn_on_gpu(x, shifts, flips):
        a = jnp.arange(POLAR_T)
        sign = jnp.where(flips > 0, -1, 1)
        idx = jnp.remainder(shifts[:, None] + sign[:, None] * a[None, :], POLAR_T)
        idx = jnp.broadcast_to(idx[:, None, :, None], x.shape)
        return jnp.take_along_axis(x, idx, axis=2)

    @jax.jit
    def sample(cache_dev, targets_dev, key):
        key, k_rows, k_shift, k_flip = jax.random.split(key, 4)
        rows = jax.random.randint(k_rows, (BATCH,), 0, n)
        x = jnp.take(cache_dev, rows, axis=0)
        shifts = jax.random.randint(k_shift, (BATCH,), 0, POLAR_T)
        flips = jax.random.randint(k_flip, (BATCH,), 0, 2)
        return turn_on_gpu(x, shifts, flips), jnp.take(targets_dev, rows, axis=0), key

    pending_loss = [None]

    def fit(x, y):
        lr = np.float32(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        s = state
        s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], loss = train_step(
            s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], lr, x, y)
        if pending_loss[0] is not None:
            ctx.step(BATCH, float(pending_loss[0]))
        pending_loss[0] = loss

    stop = threading.Event()
    threads = []
    try:
        rng = np.random.default_rng(0)
        order = rng.permutation(n)
        chunks = [order[lo:lo + BATCH] for lo in range(0, n, BATCH)]
        pending, nxt = deque(), 0
        while ctx.time_left() > stop_before and (pending or nxt < len(chunks)):
            while len(pending) < 24 and nxt < len(chunks):
                pending.append(pool.apply_async(_load_and_store, (chunks[nxt],)))
                nxt += 1
            rows, x = pending.popleft().get()
            if len(rows) == BATCH:
                fit(jax.device_put(augment(x, rng), dev), jax.device_put(targets[rows], dev))
        first_pass_done = nxt == len(chunks) and not pending
        pool.terminate()
        pool.join()

        if first_pass_done and ctx.time_left() > stop_before:
            on_gpu = False
            cache_dev = targets_dev = None
            key = None
            try:
                cache_dev = jax.device_put(np.asarray(cache), dev)
                targets_dev = jax.device_put(targets, dev)
                key = jax.device_put(jax.random.PRNGKey(1), dev)
                x0, _, key = sample(cache_dev, targets_dev, key)
                x0.block_until_ready()
                on_gpu = True
            except Exception:
                cache_dev = targets_dev = None

            if on_gpu:
                while ctx.time_left() > stop_before:
                    x, y, key = sample(cache_dev, targets_dev, key)
                    fit(x, y)
                cache_dev = targets_dev = None
            else:
                ready = queue.Queue(maxsize=12)

                def sampler(seed):
                    r = np.random.default_rng(seed)
                    while not stop.is_set():
                        rows = np.sort(r.integers(0, n, size=BATCH))
                        x = augment(np.asarray(cache[rows]), r)
                        item = (x, targets[rows])
                        while not stop.is_set():
                            try:
                                ready.put(item, timeout=0.5)
                                break
                            except queue.Full:
                                continue

                for s in range(SAMPLER_THREADS):
                    t = threading.Thread(target=sampler, args=(1000 + s,), daemon=True)
                    t.start()
                    threads.append(t)
                while ctx.time_left() > stop_before:
                    try:
                        x, y = ready.get(timeout=1.0)
                    except queue.Empty:
                        continue
                    fit(jax.device_put(x, dev), jax.device_put(y, dev))
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
        pool.terminate()
        del cache
        try:
            os.remove(path)
        except OSError:
            pass

    if pending_loss[0] is not None:
        ctx.step(BATCH, float(pending_loss[0]))
        pending_loss[0] = None
    for var, val in zip(model.trainable_variables, state["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, state["ntv"]):
        var.assign(val)

    def predict(images):
        base = [view(im) for im in images]
        k_imgs = len(base)
        blank = np.zeros((VIEW, VIEW, 3), np.uint8)
        base = np.stack(base + [blank] * (PREDICT_BATCH - k_imgs))
        views = []
        for flip in (False, True):
            for sh in TTA_SHIFTS:
                shifts = np.full(PREDICT_BATCH, sh, dtype=np.int64)
                flips = np.full(PREDICT_BATCH, flip, dtype=bool)
                views.append(turn(base, shifts, flips))
        x = np.ascontiguousarray(np.concatenate(views, axis=0))
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        out = out.reshape(N_VIEWS, PREDICT_BATCH, 30).mean(axis=0)
        return np.clip(out[:k_imgs], 0.0, 1.0)

    return {"predict": predict, "model": model}
