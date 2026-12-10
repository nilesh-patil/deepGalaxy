"""The winning file (log-polar shifted-patch transformer) trained from the shared loader, with one output head
per campaign. Nothing about the model or the recipe changes.

The network, the shifted-patch tokenisation (one linear projection of a patch concatenated with 4 half-patch
diagonal shifts), the log-polar view, the answer (sigmoids, masked MSE), the optimiser and schedule, the
precision, the batch size and the 8-view test-time mean are those of the winning file. The sequence is still 64
tokens of 16x16 samples from a 128x128 uint8 view.

The view: every image is centred on its galaxy, and the galaxy has no preferred orientation. On a polar grid
(rows = radius, columns = angle) a rotation of the galaxy about its centre is a cyclic shift along the angle
axis. The radial axis follows r = r0 (exp(c u) - 1): close to linear near the core, logarithmic further out.
Patch rows cover r = 0-7, 7-15, 15-27, 27-43, 43-63, 63-91, 91-128 and 128-176 px.

What the shared loader changes:
  * cache_view(): the module-level view function the loader's cache is built with, and the view predict()
    computes before its test-time views. It is the same bilinear, 2x2 supersampled resampling of the full
    424 px image onto the 128 (radius) x 128 (angle) grid, now computed with plain numpy gathers and no
    global state (no memoised matrix, no scipy), so that it can be imported without keras or jax and called
    from several processes.
  * augmentation (a cyclic shift of 0..127 angle bins and, half of the time, reversal of the angle axis) is
    done by the loader; the file no longer augments training images.
  * the file's own loader processes, its first pass, its view cache and its sampling on the GPU are gone:
    every batch comes from the feed, one per optimiser step, and is moved to the GPU with jax.device_put.
  * one sigmoid output layer per entry of feed.heads (named after the head), all reading the pooled
    features; the model output is the heads concatenated in order. With the main head alone the model is
    the winning model. The loss is the masked MSE of the main head plus the mean masked MSE of the other
    heads that have a counting cell in the batch. predict() returns the main head only.
  * one seed, SEED, for everything.
"""

from functools import partial

import numpy as np

SEED = 0

IDEA = "the winning log-polar shifted-patch transformer, unchanged, trained from the shared loader with one output head per campaign"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions"
FORMULATION_INPUT = "424 px image resampled (bilinear, 2x2 supersampled) to a 128 radius x 128 angle grid about the centre, r = 20(9.8^u-1) px (0.4-176); RGB/255; train: random angle shift + angle reversal; with 4 diagonal 8-sample shifted copies (wrap in angle, zero in radius; 15 ch), cut into 8x8 patches of 16x16, each 3840-vector layer-normed then linearly embedded; learned positions"
FORMULATION_OUTPUT = "one head per campaign: a separate sigmoid output layer per head over its own columns, all read from the mean of the 64 output tokens; the 30 answers are the main head; masked MSE per head (main + mean of the other heads with counting cells)"
OUTPUT_RULE = "one head per campaign; the 30 sigmoid values of the main head averaged over 8 views (4 rotations = cyclic shifts of 0, 40, 72, 104 angle bins, x mirror) of the polar image are the 30 vote fractions; nothing is renormalised within a question"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64
CACHE_VIEW = "full 424 px image (no crop) resampled to a 128 radius x 128 angle log-polar grid about the centre, r = 20(9.8^u-1) px (0.4-176), bilinear with 2x2 supersampling, RGB uint8"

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
LOADER_WORKERS = 6
N_MAIN = 30


def cache_view(img):
    """One image resampled onto the (radius, angle) grid as a (128, 128, 3) uint8 array: bilinear, 2x2
    supersampled per output sample. No global state."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    a = np.asarray(img)
    h, w = a.shape[:2]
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
    flat = a.reshape(h * w, 3).astype(np.float32)
    acc = np.zeros((nr * nt, 3), np.float32)
    for dy, dx, wgt in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx),
                        (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        idx = ((y0 + dy) * w + (x0 + dx)).ravel()
        acc += flat[idx] * (wgt / (SUB * SUB)).ravel().astype(np.float32)[:, None]
    out = acc.reshape(POLAR_R, SUB, POLAR_T, SUB, 3).sum(axis=(1, 3))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8).reshape(POLAR_R, POLAR_T, 3)


def turn(x, shifts, flips):
    """(B, R, T, C): image b rotated by shifts[b] angle bins, mirrored (angle reversed) where flips[b]."""
    a = np.arange(POLAR_T)
    sign = np.where(flips, -1, 1)
    idx = (shifts[:, None] + sign[:, None] * a[None, :]) % POLAR_T
    idx = np.broadcast_to(idx[:, None, :, None], x.shape)
    return np.take_along_axis(x, idx, axis=2)


def build_encoder(head_widths, output_activation):
    """head_widths: ordered list of (head name, number of columns)."""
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
    outs = [layers.Dense(width, activation=output_activation, dtype="float32", name=name)(x)
            for name, width in head_widths]
    if len(outs) == 1:
        out = outs[0]
    else:
        out = layers.Concatenate(axis=-1, dtype="float32", name="concatenated_heads")(outs)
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
    keras.utils.set_random_seed(SEED)
    feed = ctx.batches(batch_size=BATCH, augment="turn", seed=SEED, workers=LOADER_WORKERS)
    head_slices = [(name, sl) for name, sl in feed.heads.items()]
    head_widths = [(name, sl.stop - sl.start) for name, sl in head_slices]
    main_slice = head_slices[0][1]
    other_slices = [sl for _, sl in head_slices[1:]]

    model = build_encoder(head_widths, "sigmoid")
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

    def head_loss(pred, y, counts, sl):
        p = pred[:, sl]
        t = y[:, sl]
        m = counts[:, sl]
        diff = jnp.where(m, p - jnp.where(m, t, 0.0), 0.0)
        n_cells = jnp.sum(m.astype(jnp.float32))
        return jnp.sum(diff * diff) / jnp.maximum(n_cells, 1.0), n_cells

    def loss_fn(tv, ntv, x, y, mask):
        pred, ntv_new = model.stateless_call(tv, ntv, x, training=True)
        pred = jnp.asarray(pred, jnp.float32)
        counts = jnp.logical_and(mask > 0.5, jnp.isfinite(y))
        loss, _ = head_loss(pred, y, counts, main_slice)
        if other_slices:
            total_other = jnp.zeros((), jnp.float32)
            n_present = jnp.zeros((), jnp.float32)
            for sl in other_slices:
                l_h, n_h = head_loss(pred, y, counts, sl)
                present = (n_h > 0.0).astype(jnp.float32)
                total_other = total_other + present * l_h
                n_present = n_present + present
            loss = loss + total_other / jnp.maximum(n_present, 1.0)
        return loss, ntv_new

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    @partial(jax.jit, donate_argnums=(0, 2, 3))
    def train_step(tv, ntv, mom, sec, count, lr, x, y, mask):
        (loss, ntv_new), grads = grad_fn(tv, ntv, x, y, mask)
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

    pending_loss = [None]

    def fit(x, y, mask):
        lr = np.float32(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        s = state
        s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], loss = train_step(
            s["tv"], s["ntv"], s["mom"], s["sec"], s["count"], lr, x, y, mask)
        if pending_loss[0] is not None:
            ctx.step(BATCH, float(pending_loss[0]))
        pending_loss[0] = loss

    try:
        while ctx.time_left() > stop_before:
            x, y, mask = next(feed)
            fit(jax.device_put(np.ascontiguousarray(x, dtype=np.uint8), dev),
                jax.device_put(np.asarray(y, dtype=np.float32), dev),
                jax.device_put(np.asarray(mask, dtype=np.float32), dev))
    finally:
        close = getattr(feed, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    if pending_loss[0] is not None:
        ctx.step(BATCH, float(pending_loss[0]))
        pending_loss[0] = None
    for var, val in zip(model.trainable_variables, state["tv"]):
        var.assign(val)
    for var, val in zip(model.non_trainable_variables, state["ntv"]):
        var.assign(val)

    n_cols = sum(width for _, width in head_widths)

    def predict(images):
        base = [cache_view(im) for im in images]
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
        out = out.reshape(N_VIEWS, PREDICT_BATCH, n_cols)[:, :, main_slice].mean(axis=0)
        return np.clip(out[:k_imgs, :N_MAIN], 0.0, 1.0)

    return {"predict": predict, "model": model}
