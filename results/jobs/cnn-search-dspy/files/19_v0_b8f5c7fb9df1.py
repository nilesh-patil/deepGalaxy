"""DeiT-Small distilled (ImageNet, keras_hub) as candidate 5af368571308. One change: the input
resolution.

In the earlier rung the transformer always computed on a 224 px patch grid (14 x 14 patches of 16 px),
but it was fed 144 px images upsampled to 224. About half of the pixels it processed carried no new
information. The central 50 % of the 424 px field is 212 px, so here the network gets that field at
224 px, which is essentially native resolution. The network, the patch grid and so the GPU cost per
image are unchanged.

A RAM cache of 172k images at 224 px would be 26 GB, too much for this machine. Every image is seen
only about four times in the budget. The images are therefore decoded on the fly by 6 loader processes,
which deliver well above the ~650 images/s the network consumes. Each batch comes from a shuffled pass
over the training split, with at most 24 batches in flight.

Unchanged: flips / any-angle rotation / zoom 0.9-1.1 on the GPU (now at 224 px), scaling as the
preset's image converter says, class token + mean token head with LayerNorm and Dense(30) logits, the
multinomial NLL of the vote counts with a per-question softmax, AdamW (0.05) at peak 1e-4, warm-up +
cosine to zero over the time budget, mixed_float16, batch 64, 8-view flip / quarter-turn averaging.
"""

import math
import multiprocessing
import time
from collections import deque

import numpy as np
from PIL import Image

IDEA = "ViT at its own resolution: DeiT-Small distilled (ImageNet) fed real 224 px of the 50% field (decoded on the fly) instead of 144 px images upsampled to its 224 px patch grid"
CATEGORY = "data"
FAMILY = "transformer"
PRETRAINED = "imagenet: keras_hub DeiTBackbone deit_small_distilled_patch16_224_imagenet"
INPUT_PX = 224
LOSS = "multinomial negative log-likelihood of the vote counts with a softmax per question, summed over questions (unasked questions add nothing)"

PRESET = "deit_small_distilled_patch16_224_imagenet"
BATCH = 64
PEAK_LR = 1e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 500
CROP_FRAC = 0.5
WORKERS = 6
AHEAD = 24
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


def _load_batch(rows):
    return np.stack([load_px(_SPLIT.image(int(i))) for i in rows])


def batches(pool, n_rows, rng):
    """(rows, uint8 images) of shuffled passes over the split, at most AHEAD batches in flight."""
    pending = deque()

    def row_source():
        while True:
            order = rng.permutation(n_rows)
            for lo in range(0, n_rows - BATCH + 1, BATCH):
                yield order[lo:lo + BATCH]

    src = row_source()
    while True:
        while len(pending) < AHEAD:
            r = next(src)
            pending.append((r, pool.apply_async(_load_batch, (r,))))
        r, res = pending.popleft()
        yield r, res.get()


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
            cx = cy = (INPUT_PX - 1) / 2.0
            a2 = cx - c * cx + si * cy
            b2 = cy - si * cx - c * cy
            z = ops.zeros_like(c)
            t = ops.stack([c, -si, a2, si, c, b2, z, z], axis=1)
            return ops.image.affine_transform(x, t, interpolation="bilinear", fill_mode="reflect")

    class ScaleInput(keras.layers.Layer):
        """0..255 -> the scaling the pretrained weights expect."""

        def __init__(self, scale, offset, **kw):
            super().__init__(**kw)
            self.scale_values = scale
            self.offset_values = offset

        def call(self, x):
            s = ops.convert_to_tensor(self.scale_values, dtype=x.dtype)
            o = ops.convert_to_tensor(self.offset_values, dtype=x.dtype)
            return x * s + o

    class TokenPool(keras.layers.Layer):
        """Class token concatenated with the mean of all tokens."""

        def call(self, t):
            return ops.concatenate([t[:, 0, :], ops.mean(t, axis=1)], axis=-1)

    return GalaxyAugment, ScaleInput, TokenPool


def load_backbone():
    import keras_hub

    try:
        return keras_hub.models.DeiTBackbone.from_preset(PRESET, dtype="mixed_float16")
    except Exception:
        return keras_hub.models.DeiTBackbone.from_preset(PRESET)


def build_model():
    import keras

    GalaxyAugment, ScaleInput, TokenPool = make_layers()
    scale, offset = input_scaling()
    inp = keras.Input((INPUT_PX, INPUT_PX, 3), dtype="uint8", name="image")
    x = GalaxyAugment(dtype="float32")(inp)
    x = ScaleInput(scale, offset, dtype="float32")(x)
    backbone = load_backbone()
    tokens = backbone(x)
    if isinstance(tokens, dict):
        tokens = list(tokens.values())[0]
    x = TokenPool()(tokens)
    x = keras.layers.LayerNormalization(epsilon=1e-6, name="head_norm")(x)
    out = keras.layers.Dense(30, dtype="float32", name="answer_logits")(x)
    return keras.Model(inp, out, name="deit_small_multinomial_native224")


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
    feed = batches(pool, n, np.random.default_rng(1))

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
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "token", "embedding"])
    model.compile(optimizer=opt, loss=make_multinomial_loss(q_matrix, q_of_answer))

    step = 0
    t_first = None
    while ctx.time_left() > MARGIN:
        if t_first is None and ctx.time_left() < FIRST_STEP_RESERVE:
            break
        rows, x = next(feed)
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
            for k in range(4):
                for fl in (False, True):
                    v = np.rot90(x, k, axes=(1, 2))
                    if fl:
                        v = v[:, :, ::-1]
                    total += fractions(model.predict_on_batch(np.ascontiguousarray(v)))
            out.append(np.clip(total / 8.0, 0.0, 1.0)[:m])
        return np.concatenate(out)

    return {"predict": predict, "model": model}
