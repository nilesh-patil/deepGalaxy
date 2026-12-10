"""DeiT-Small (distilled, ImageNet, keras_hub) in place of ConvNeXtTiny; same images, same loss.

The step is the backbone family: a ViT with 16 px patches instead of a convnet. To keep the information
given to the network identical to candidate b0b8629413be, the cache still holds 144 px images of the
central 70 % of the field. The flips / rotation / zoom run at 144 px on the GPU, and only then is the
image resized (bilinear) to the 224 px grid the pretrained position embeddings were trained on (14 x 14
patches). The network therefore sees 224 px, upsampled from 144 px.
Input scaling: read from the preset's image converter (x * scale + offset) when it is available and
sane, otherwise ImageNet mean / std. The head is the class token concatenated with the mean of all
tokens, then LayerNorm and Dense(30, sigmoid) in float32 giving Dirichlet concentrations
alpha = 1 + 99 s. The peak learning rate is 1e-4, the usual ViT fine-tuning rate. No weight decay on
biases, norms, the position embedding or the class / distillation tokens.

Unchanged: Dirichlet-multinomial NLL of the vote counts per question summed over questions (unasked
questions add nothing), AdamW (0.05), warm-up + cosine to zero over the time budget, mixed_float16,
batch 64, prediction = mean of alpha_i / A over 8 flips / quarter turns.
"""

import math
import multiprocessing
import threading
import time

import numpy as np
from PIL import Image

IDEA = "ViT rung: DeiT-Small distilled (ImageNet, keras_hub) instead of ConvNeXtTiny, same 144 px images upsampled to its 224 px patch grid, same Dirichlet loss"
CATEGORY = "architecture"
FAMILY = "transformer"
PRETRAINED = "imagenet: keras_hub DeiTBackbone deit_small_distilled_patch16_224_imagenet"
INPUT_PX = 224
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add nothing)"

PRESET = "deit_small_distilled_patch16_224_imagenet"
CACHE_PX = 144
BATCH = 64
PEAK_LR = 1e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 500
CROP_FRAC = 0.7
WORKERS = 7
CHUNK = 128
MARGIN = 15.0


def load_px(img, px=CACHE_PX):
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
        self.x = np.empty((n, CACHE_PX, CACHE_PX, 3), np.uint8)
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


def input_scaling():
    """(scale, offset) per channel for 0..255 RGB input: the preset's converter, else ImageNet mean/std."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    scale, offset = 1.0 / (255.0 * std), -mean / std
    try:
        import keras_hub

        conv = keras_hub.layers.ImageConverter.from_preset(PRESET)
        s, o = getattr(conv, "scale", None), getattr(conv, "offset", None)
        if s is not None:
            s = np.broadcast_to(np.asarray(s, np.float64).reshape(-1), (3,)).copy()
            o = np.zeros(3) if o is None else np.broadcast_to(np.asarray(o, np.float64).reshape(-1), (3,)).copy()
            lo, hi = o, 255.0 * s + o
            if np.all(lo > -5.0) and np.all(lo < 0.5) and np.all(hi > 0.5) and np.all(hi < 5.0):
                scale, offset = s, o
    except Exception:
        pass
    return [float(v) for v in scale], [float(v) for v in offset]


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
            cx = cy = (CACHE_PX - 1) / 2.0
            a2 = cx - c * cx + si * cy
            b2 = cy - si * cx - c * cy
            z = ops.zeros_like(c)
            t = ops.stack([c, -si, a2, si, c, b2, z, z], axis=1)
            return ops.image.affine_transform(x, t, interpolation="bilinear", fill_mode="reflect")

    class ToPatchGrid(keras.layers.Layer):
        """144 px 0..255 -> 224 px, scaled as the pretrained weights expect."""

        def __init__(self, scale, offset, **kw):
            super().__init__(**kw)
            self.scale_values = scale
            self.offset_values = offset

        def call(self, x):
            x = ops.image.resize(x, (INPUT_PX, INPUT_PX), interpolation="bilinear")
            s = ops.convert_to_tensor(self.scale_values, dtype=x.dtype)
            o = ops.convert_to_tensor(self.offset_values, dtype=x.dtype)
            return x * s + o

    class TokenPool(keras.layers.Layer):
        """Class token concatenated with the mean of all tokens."""

        def call(self, t):
            return ops.concatenate([t[:, 0, :], ops.mean(t, axis=1)], axis=-1)

    return GalaxyAugment, ToPatchGrid, TokenPool


def load_backbone():
    import keras_hub

    try:
        return keras_hub.models.DeiTBackbone.from_preset(PRESET, dtype="mixed_float16")
    except Exception:
        return keras_hub.models.DeiTBackbone.from_preset(PRESET)


def build_model():
    import keras

    GalaxyAugment, ToPatchGrid, TokenPool = make_layers()
    scale, offset = input_scaling()
    inp = keras.Input((CACHE_PX, CACHE_PX, 3), dtype="uint8", name="image")
    x = GalaxyAugment(dtype="float32")(inp)
    x = ToPatchGrid(scale, offset, dtype="float32")(x)
    backbone = load_backbone()
    tokens = backbone(x)
    if isinstance(tokens, dict):
        tokens = list(tokens.values())[0]
    x = TokenPool()(tokens)
    x = keras.layers.LayerNormalization(epsilon=1e-6, name="head_norm")(x)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32", name="answers")(x)
    return keras.Model(inp, out, name="deit_small_dirichlet")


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
    model = build_model()
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "token", "embedding"])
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
