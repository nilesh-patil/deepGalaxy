"""ConvNeXtTiny (ImageNet), Dirichlet-multinomial loss, as candidate b0b8629413be, with one change:
the network sees 192 px instead of 144 px of the same central 70 % of the field.

That is 0.65 of the native resolution instead of 0.48, at about 1.8x the cost per image, so the
network sees roughly half as many images in the budget. This is the "larger input" step of the
morphology literature, which works at 224 px. The jpeg is decoded at full size (draft mode cannot
reduce a 424 px jpeg to 275 px). A cache of all 172k images at 192 px is 19 GB of uint8. It is sized
from the memory actually available at start-up: if all of it does not fit, a random subset is cached.
The cache is filled in the background, and training samples from whatever is cached so far.

Unchanged: Dirichlet concentrations alpha = 1 + 99 * sigmoid(z), negative log-likelihood of the
vote counts per question summed over questions (unasked questions add nothing), divided by 10;
GPU flips / any-angle rotation / mild zoom, AdamW (0.05), warm-up + cosine to zero over the time
budget, mixed_float16, batch 64, prediction = mean of alpha_i / A over 8 flips / quarter turns.
"""

import math
import multiprocessing
import threading
import time

import numpy as np
from PIL import Image

IDEA = "ConvNeXtTiny Dirichlet rung at a larger input: 192 px instead of 144 px of the same 70% field (more resolution, fewer images seen in the budget)"
CATEGORY = "data"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny weights='imagenet'"
INPUT_PX = 192
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add nothing)"

BATCH = 64
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 500
CROP_FRAC = 0.7
WORKERS = 7
CHUNK = 128
MARGIN = 15.0
RESERVED_BYTES = 4e9    # RAM left for the main process, JAX and the loader processes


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


def mem_available():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024.0
    except Exception:
        pass
    return 24e9


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _decode_chunk(rows):
    return rows, np.stack([load_px(_SPLIT.image(int(i))) for i in rows])


class Cache:
    """RAM cache of decoded images in slots 0..filled-1; rows[slot] is the training row of a slot."""

    def __init__(self, pool, rows_to_cache):
        m = len(rows_to_cache)
        self.x = np.empty((m, INPUT_PX, INPUT_PX, 3), np.uint8)
        self.rows = np.zeros(m, np.int64)
        self.filled = 0
        chunks = [rows_to_cache[i:i + CHUNK] for i in range(0, m, CHUNK)]
        self._it = pool.imap_unordered(_decode_chunk, chunks)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            for rows, arr in self._it:
                lo = self.filled
                k = len(rows)
                self.x[lo:lo + k] = arr
                self.rows[lo:lo + k] = rows
                self.filled = lo + k
        except Exception:
            pass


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


def build_model():
    import keras

    GalaxyAugment = make_augment()
    inp = keras.Input((INPUT_PX, INPUT_PX, 3), dtype="uint8", name="image")
    x = GalaxyAugment(dtype="float32")(inp)
    base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet",
                                           input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    x = base(x)
    x = keras.layers.LayerNormalization(epsilon=1e-6, name="head_norm")(x)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32", name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_dirichlet_192")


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
    per_image = INPUT_PX * INPUT_PX * 3
    n_cache = int(max(1024, min(n, (mem_available() - RESERVED_BYTES) / per_image)))
    n_cache = min(n, n_cache)
    rows_to_cache = np.random.default_rng(0).permutation(n)[:n_cache]
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    cache = Cache(pool, rows_to_cache)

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
    model = build_model()
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=opt, loss=make_dirichlet_loss(q_matrix))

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
        slots = rng.integers(0, filled, BATCH)
        x = cache.x[slots]
        y = counts[cache.rows[slots]]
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
