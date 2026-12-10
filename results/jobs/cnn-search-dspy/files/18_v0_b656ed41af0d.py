"""ConvNeXtTiny (ImageNet), 144 px of the central 50 % of the field, multinomial NLL of the vote counts,
as candidate 80d6c6c670d3. One change: the test-time augmentation.

The best rung averages 8 views: 4 quarter turns times 2 flips. Galaxy morphology does not depend on
orientation, and training rotates every image by a uniformly random angle. Every training image was
therefore resampled bilinearly once on the GPU. The unrotated test views were not.

This rung averages 24 views. The base image is rotated by 0, 30 and 60 degrees, and each of those is
taken through the 4 quarter turns and 2 flips. That covers 12 angles 30 degrees apart, each mirrored
and not. The 30 / 60 degree rotations use the same affine transform, bilinear interpolation and
reflected edges as the training augmentation, run as a compiled function on the GPU and rounded back
to uint8. The prediction is the mean of the per-question softmax over the 24 views.

Training is unchanged: uint8 RAM cache filled by loader processes, GPU flips / any-angle rotation /
mild zoom, AdamW (0.05), warm-up + cosine to zero over the time budget, mixed_float16, batch 64.
"""

import math
import multiprocessing
import threading
import time

import numpy as np
from PIL import Image

IDEA = "Best rung (ConvNeXtTiny, 144 px, 50% crop, multinomial NLL) with 24-view test-time augmentation (rotations by 0/30/60 degrees x quarter turns x flips) instead of 8 flips/quarter turns"
CATEGORY = "science prior"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny weights='imagenet'"
INPUT_PX = 144
LOSS = "multinomial negative log-likelihood of the vote counts with a softmax per question, summed over questions (unasked questions add nothing)"

BATCH = 64
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 500
CROP_FRAC = 0.5
WORKERS = 7
CHUNK = 128
MARGIN = 15.0
FIRST_STEP_RESERVE = 100.0
TTA_ANGLES = (0.0, 30.0, 60.0)


def load_px(img, px=INPUT_PX):
    """424 px jpeg -> central CROP_FRAC of the field -> px x px uint8 RGB."""
    need = int(math.ceil(px / CROP_FRAC))
    try:
        img.draft("RGB", (need, need))
    except Exception:
        pass
    img = img.convert("RGB")
    w, h = img.size
    box = (w * (1 - CROP_FRAC) / 2, h * (1 - CROP_FRAC) / 2, w * (1 + CROP_FRAC) / 2, h * (1 + CROP_FRAC) / 2)
    img = img.resize((px, px), Image.Resampling.BILINEAR, box=box)
    return np.asarray(img, dtype=np.uint8)


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _decode_chunk(rows):
    return rows, np.stack([load_px(_SPLIT.image(int(i))) for i in rows])


class Cache:
    """RAM cache of decoded images, filled in the background in a random order."""

    def __init__(self, pool, n):
        self.x = np.empty((n, INPUT_PX, INPUT_PX, 3), np.uint8)
        self.ready = np.zeros(n, np.int64)
        self.filled = 0
        order = np.random.default_rng(0).permutation(n)
        chunks = [order[i:i + CHUNK] for i in range(0, n, CHUNK)]
        self._it = pool.imap_unordered(_decode_chunk, chunks)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            for rows, arr in self._it:
                self.x[rows] = arr
                self.ready[self.filled:self.filled + len(rows)] = rows
                self.filled += len(rows)
        except Exception:
            pass


def rotation_matrix(theta, scale, cx):
    """Projective transform (8 numbers) of a rotation by theta about the centre, as the augmentation uses."""
    c = math.cos(theta) / scale
    si = math.sin(theta) / scale
    a2 = cx - c * cx + si * cx
    b2 = cx - si * cx - c * cx
    return [c, -si, a2, si, c, b2, 0.0, 0.0]


def make_augment():
    import keras
    from keras import ops

    class GalaxyAugment(keras.layers.Layer):
        """uint8 -> float32; in training: random flip, rotation by any angle (reflect), zoom 0.9-1.1."""

        def __init__(self, **kw):
            super().__init__(**kw)
            self.seed_generator = keras.random.SeedGenerator(1234)

        def call(self, x, training=None):
            x = ops.cast(x, "float32")
            if not training:
                return x
            n = ops.shape(x)[0]
            flip = keras.random.uniform((n, 1, 1, 1), seed=self.seed_generator) < 0.5
            x = ops.where(flip, ops.flip(x, axis=2), x)
            theta = keras.random.uniform((n,), 0.0, 2 * math.pi, seed=self.seed_generator)
            s = keras.random.uniform((n,), 0.9, 1.1, seed=self.seed_generator)
            c = ops.cos(theta) / s
            si = ops.sin(theta) / s
            cx = cy = (INPUT_PX - 1) / 2.0
            a2 = cx - c * cx + si * cy
            b2 = cy - si * cx - c * cy
            z = ops.zeros_like(c)
            t = ops.stack([c, -si, a2, si, c, b2, z, z], axis=1)
            return ops.image.affine_transform(x, t, interpolation="bilinear", fill_mode="reflect")

    return GalaxyAugment


def make_rotator():
    """Compiled GPU rotation of a uint8 batch by a fixed angle (bilinear, reflected edges), back to uint8."""
    import jax
    from keras import ops

    def rot(x, t):
        return ops.image.affine_transform(x, t, interpolation="bilinear", fill_mode="reflect")

    rot_jit = jax.jit(rot)
    cx = (INPUT_PX - 1) / 2.0

    def rotate(x_uint8, degrees):
        t = np.tile(np.asarray([rotation_matrix(math.radians(degrees), 1.0, cx)], np.float32), (len(x_uint8), 1))
        y = np.asarray(rot_jit(x_uint8.astype(np.float32), t))
        return np.clip(np.rint(y), 0, 255).astype(np.uint8)

    return rotate


def build_model():
    import keras

    GalaxyAugment = make_augment()
    inp = keras.Input((INPUT_PX, INPUT_PX, 3), dtype="uint8", name="image")
    x = GalaxyAugment(dtype="float32")(inp)
    base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet",
                                           input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    x = base(x)
    x = keras.layers.LayerNormalization(epsilon=1e-6, name="head_norm")(x)
    out = keras.layers.Dense(30, dtype="float32", name="answer_logits")(x)
    return keras.Model(inp, out, name="convnext_tiny_multinomial_tta24")


def make_multinomial_loss(q_matrix, q_of_answer):
    """q_matrix (30, n_questions) one-hot: which question each answer belongs to."""
    n_q = float(q_matrix.shape[1])
    idx_np = np.asarray(q_of_answer, np.int32)

    def multinomial_nll(y_true, y_pred):
        import jax
        import jax.numpy as jnp

        hi = jax.lax.Precision.HIGHEST
        q = jnp.asarray(q_matrix)
        idx = jnp.asarray(idx_np)
        k = jnp.asarray(y_true, jnp.float32)
        z = jnp.asarray(y_pred, jnp.float32)
        zq = jnp.where(q[None, :, :] > 0, z[:, :, None], -jnp.inf)      # (n, 30, Q)
        m = jax.lax.stop_gradient(jnp.max(zq, axis=1))                    # (n, Q)
        zc = z - m[:, idx]
        s = jnp.matmul(jnp.exp(zc), q, precision=hi)                       # (n, Q)
        logp = zc - jnp.log(s)[:, idx]
        return -jnp.sum(k * logp, axis=-1) / n_q

    return multinomial_nll


def train(ctx):
    split = ctx.train_split()
    n = len(split)
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    cache = Cache(pool, n)

    q_of_answer = []
    for qi, (_, answers) in enumerate(ctx.questions.items()):
        q_of_answer += [qi] * len(answers)
    q_of_answer = np.asarray(q_of_answer)
    n_q = int(q_of_answer.max()) + 1
    q_matrix = np.zeros((len(q_of_answer), n_q), np.float32)
    q_matrix[np.arange(len(q_of_answer)), q_of_answer] = 1.0
    groups = [np.where(q_of_answer == qi)[0] for qi in range(n_q)]
    votes = np.asarray(split.votes, np.float32)
    counts = np.rint(np.nan_to_num(np.asarray(split.targets, np.float32)) * votes[:, q_of_answer]).astype(np.float32)

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model()
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=opt, loss=make_multinomial_loss(q_matrix, q_of_answer))

    rng = np.random.default_rng(1)
    while cache.filled < 8 * BATCH and ctx.time_left() > MARGIN:
        time.sleep(0.05)
    step = 0
    t_first = None
    while ctx.time_left() > MARGIN:
        filled = cache.filled
        if filled == 0:
            time.sleep(0.05)
            continue
        if t_first is None and ctx.time_left() < FIRST_STEP_RESERVE:
            break
        rows = cache.ready[rng.integers(0, filled, BATCH)]
        x = cache.x[rows]
        y = counts[rows]
        progress = 0.0 if t_first is None else min(1.0, (t_first - ctx.time_left()) / max(t_first - MARGIN, 1.0))
        opt.learning_rate = PEAK_LR * min(1.0, (step + 1) / WARMUP_STEPS) * 0.5 * (1 + math.cos(math.pi * progress))
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
        step += 1
        if t_first is None:
            t_first = ctx.time_left()
    pool.terminate()
    cache.x = None

    rotate = make_rotator()

    def fractions(z):
        z = np.asarray(z, np.float64)
        p = np.empty_like(z)
        for g in groups:
            e = np.exp(z[:, g] - z[:, g].max(axis=1, keepdims=True))
            p[:, g] = e / e.sum(axis=1, keepdims=True)
        return p

    def predict(images):
        out = []
        for lo in range(0, len(images), BATCH):
            x = np.stack([load_px(im) for im in images[lo:lo + BATCH]])
            m = len(x)
            if m < BATCH:
                x = np.concatenate([x, np.zeros((BATCH - m,) + x.shape[1:], np.uint8)])
            total = np.zeros((BATCH, 30), np.float64)
            views = 0
            for angle in TTA_ANGLES:
                xa = x if angle == 0.0 else rotate(x, angle)
                for k in range(4):
                    for fl in (False, True):
                        v = np.rot90(xa, k, axes=(1, 2))
                        if fl:
                            v = v[:, :, ::-1]
                        total += fractions(model.predict_on_batch(np.ascontiguousarray(v)))
                        views += 1
            out.append(np.clip(total / views, 0.0, 1.0)[:m])
        return np.concatenate(out)

    return {"predict": predict, "model": model}
