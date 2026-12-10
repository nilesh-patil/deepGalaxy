"""ImageNet-pretrained ConvNeXtTiny, fine-tuned at 144 px: the same file as the ResNet50 rung of this
generation with only the backbone swapped.

* Backbone: keras.applications ConvNeXtTiny with weights="imagenet" (its own input normalisation is
  inside the model, it takes 0..255), global average pooling, LayerNorm, Dense(30, sigmoid) in float32.
* Pipeline (unchanged): loader processes decode each jpeg once with PIL draft mode, central 70 % of
  the field, 144 px, uint8 RAM cache filled in the background; random flips, rotation by any angle
  (reflected edges) and a mild zoom on the GPU inside the model.
* Loss (unchanged): mean squared error over the answers of questions that were asked.
* Optimiser (unchanged): AdamW, weight decay 0.05, 500 warm-up steps, cosine to zero at the end of the
  time budget, mixed_float16, batch 64. Prediction: mean over the 8 flips / quarter turns.
"""

import math
import multiprocessing
import threading
import time

import numpy as np
from PIL import Image

IDEA = "ConvNeXtTiny (ImageNet) instead of ResNet50, same 144 px cached pipeline, masked MSE, AdamW+cosine and 8-fold TTA"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny weights='imagenet'"
INPUT_PX = 144
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 500
CROP_FRAC = 0.7
WORKERS = 7
CHUNK = 128
MARGIN = 15.0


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
    return keras.Model(inp, out, name="convnext_tiny_gal")


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def train(ctx):
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, np.float32)
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    cache = Cache(pool, n)

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model()
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=opt, loss=masked_mse)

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
        y = targets[rows]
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
                    total += np.asarray(model.predict_on_batch(np.ascontiguousarray(v)), np.float64)
            out.append(np.clip(total / 8.0, 0.0, 1.0)[:m])
        return np.concatenate(out)

    return {"predict": predict, "model": model}
