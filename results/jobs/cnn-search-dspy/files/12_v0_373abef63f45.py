"""Progressive resizing for candidate 47a98834ea1f: same network, loss, images and prediction; only the
use of the time budget changes.

The GPU is the limit for ConvNeXtTiny at 144 px (about 1000 images/s). For the first SWITCH_FRAC of the
training time every augmented 144 px image is downscaled on the GPU to 112 px (antialiased bilinear)
before the backbone, which costs about 0.6 times as much per image. For the rest of the time the
network trains at the full 144 px, the size it is evaluated at. The effect is about 1.3 to 1.4 times as
many images seen in the budget, with the fine detail learnt at the end (as in EfficientNetV2's
progressive learning, without the changing regularisation).

How: the backbone is built for any input size, and two Keras models share all their layers (augment,
backbone, head) and a single optimiser, so the Adam moments and the weights carry over at the switch.
The second model compiles its own training step at the switch (about a minute); the switch is skipped
if that would not fit in the remaining time. Prediction always uses the 144 px model.

Unchanged: 144 px cache of the central 50 % of the field, Dirichlet concentration alpha = 1 + 99
sigmoid(z) per answer, negative log-likelihood of the vote counts under a Dirichlet-multinomial per
question summed over questions (unasked questions add nothing), GPU flips / any-angle rotation / mild
zoom, AdamW (0.05), warm-up + cosine to zero over the time budget, mixed_float16 (one explicit
loss-scale optimiser shared by both models), batch 64, prediction = mean of alpha_i / A over 8 flips /
quarter turns.
"""

import math
import multiprocessing
import threading
import time

import numpy as np
from PIL import Image

IDEA = "Progressive resizing of the best rung: first 60% of the training time at 112 px (downscaled on the GPU), then 144 px, same weights and optimiser state, to see more images in the budget"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny weights='imagenet'"
INPUT_PX = 144
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add nothing)"

BATCH = 64
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 500
CROP_FRAC = 0.5
LOW_PX = 112
SWITCH_FRAC = 0.6
WORKERS = 7
CHUNK = 128
MARGIN = 15.0
FIRST_STEP_RESERVE = 100.0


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


def make_layers():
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

    class Shrink(keras.layers.Layer):
        """144 px -> LOW_PX, antialiased bilinear."""

        def call(self, x):
            return ops.image.resize(x, (LOW_PX, LOW_PX), interpolation="bilinear", antialias=True)

    return GalaxyAugment, Shrink


def build_models():
    """Two models sharing every weight: one trains at LOW_PX, the other at INPUT_PX."""
    import keras

    GalaxyAugment, Shrink = make_layers()
    aug = GalaxyAugment(dtype="float32", name="augment")
    shrink = Shrink(dtype="float32", name="shrink")
    base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet",
                                           input_shape=(None, None, 3), pooling="avg")
    norm = keras.layers.LayerNormalization(epsilon=1e-6, name="head_norm")
    head = keras.layers.Dense(30, activation="sigmoid", dtype="float32", name="answers")

    inp_lo = keras.Input((INPUT_PX, INPUT_PX, 3), dtype="uint8", name="image_lo")
    out_lo = head(norm(base(shrink(aug(inp_lo)))))
    model_lo = keras.Model(inp_lo, out_lo, name="convnext_tiny_dirichlet_low")

    inp_hi = keras.Input((INPUT_PX, INPUT_PX, 3), dtype="uint8", name="image_hi")
    out_hi = head(norm(base(aug(inp_hi))))
    model_hi = keras.Model(inp_hi, out_hi, name="convnext_tiny_dirichlet_full")
    return model_lo, model_hi


def make_dirichlet_loss(q_matrix):
    """q_matrix (30, n_questions) one-hot: which question each answer belongs to."""
    n_q = float(q_matrix.shape[1])

    def dirichlet_multinomial_nll(y_true, y_pred):
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import gammaln

        hi = jax.lax.Precision.HIGHEST
        q = jnp.asarray(q_matrix)
        k = jnp.asarray(y_true, jnp.float32)
        alpha = 1.0 + 99.0 * jnp.asarray(y_pred, jnp.float32)
        n_votes = jnp.matmul(k, q, precision=hi)
        a_sum = jnp.matmul(alpha, q, precision=hi)
        per_q = gammaln(a_sum) - gammaln(n_votes + a_sum)
        per_a = gammaln(k + alpha) - gammaln(alpha)
        return -(jnp.sum(per_q, axis=-1) + jnp.sum(per_a, axis=-1)) / n_q

    return dirichlet_multinomial_nll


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
    votes = np.asarray(split.votes, np.float32)
    counts = np.rint(np.nan_to_num(np.asarray(split.targets, np.float32)) * votes[:, q_of_answer]).astype(np.float32)

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")
    model_lo, model_hi = build_models()
    inner = keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY)
    inner.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    opt = keras.optimizers.LossScaleOptimizer(inner)
    loss = make_dirichlet_loss(q_matrix)
    model_lo.compile(optimizer=opt, loss=loss)
    model_hi.compile(optimizer=opt, loss=loss)

    rng = np.random.default_rng(1)
    while cache.filled < 8 * BATCH and ctx.time_left() > MARGIN:
        time.sleep(0.05)
    step = 0
    t_first = None
    first_cost = 60.0
    current = model_lo
    switched = False
    while ctx.time_left() > MARGIN:
        filled = cache.filled
        if filled == 0:
            time.sleep(0.05)
            continue
        if t_first is None and ctx.time_left() < FIRST_STEP_RESERVE:
            break
        progress = 0.0 if t_first is None else min(1.0, (t_first - ctx.time_left()) / max(t_first - MARGIN, 1.0))
        if not switched and t_first is not None and progress >= SWITCH_FRAC:
            switched = True
            if ctx.time_left() > MARGIN + 2.0 * first_cost + 10.0:
                current = model_hi
        rows = cache.ready[rng.integers(0, filled, BATCH)]
        x = cache.x[rows]
        y = counts[rows]
        inner.learning_rate = PEAK_LR * min(1.0, (step + 1) / WARMUP_STEPS) * 0.5 * (1 + math.cos(math.pi * progress))
        t0 = time.time()
        current.reset_metrics()
        logs = current.train_on_batch(x, y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
        step += 1
        if t_first is None:
            t_first = ctx.time_left()
            first_cost = time.time() - t0
    pool.terminate()
    cache.x = None

    model = model_hi

    def fractions(s):
        alpha = 1.0 + 99.0 * np.asarray(s, np.float64)
        a_sum = alpha @ q_matrix.astype(np.float64)
        return alpha / a_sum[:, q_of_answer]

    def predict(images):
        out = []
        for lo in range(0, len(images), BATCH):
            x = np.stack([load_px(im) for im in images[lo:lo + BATCH]])
            m = len(x)
            if m < BATCH:
                x = np.concatenate([x, np.zeros((BATCH - m,) + x.shape[1:], np.uint8)])
            total = np.zeros((BATCH, 30), np.float64)
            for k in range(4):
                for fl in (False, True):
                    v = np.rot90(x, k, axes=(1, 2))
                    if fl:
                        v = v[:, :, ::-1]
                    total += fractions(model.predict_on_batch(np.ascontiguousarray(v)))
            out.append(np.clip(total / 8.0, 0.0, 1.0)[:m])
        return np.concatenate(out)

    return {"predict": predict, "model": model}
