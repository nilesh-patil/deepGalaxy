"""Rung: the vision transformer (ImageNet-pretrained DeiT-Small, distilled) on the tight-crop loader.

One named step from the transformer rung ea864c2f8723 (0.1807): what the 224 px input shows.

That rung decoded the jpeg at half size (212 px) and resized the central 83 % of the frame to
224 px. So it upsampled a low-resolution view, and one input pixel covered about 1.6 native
pixels. The same change of view was the largest single gain on the ConvNeXt side: 3069516940b1
went from 0.1768 to 0.1751. Here the transformer gets that loader. The jpeg is decoded at full
size and the central 50 % of the frame (212 native px, about +-2.5 petroR90) is resized to
224 px, so one input pixel covers 0.95 native pixels. The galaxy now fills the 14 x 14 grid of
16 px patches instead of its central part. Augmentation is as in the best rung: a square of
side ~1.42 x the crop is cut out around the jittered centre and rotated by a random angle (no
corners reach the inner crop), the inner crop is resized, and then random flips are applied.

Everything else is unchanged from ea864c2f8723:
  * the keras_hub DeiTBackbone preset deit_small_distilled_patch16_224_imagenet (22M);
  * the head: class token + distillation token + mean of patch tokens -> LayerNorm ->
    dropout 0.1 -> 30 sigmoid outputs, biases at the logits of the mean vote fractions;
  * the DeiT input scaling inside the model, bfloat16 mixed precision;
  * masked MSE on the vote fractions of asked questions;
  * AdamW 1e-4 with global clipping at 1.0 and a wall-clock cosine schedule;
  * the 8-view dihedral test-time average.
Comparing against 3069516940b1 isolates the backbone: ViT vs ConvNeXt on the same view of the sky.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "DeiT-Small (distilled) vision transformer fed the tight 50% central crop decoded at full resolution (224 px, ~native) instead of the 83% half-resolution crop"
CATEGORY = "data"
FAMILY = "transformer"
PRETRAINED = "imagenet: deit_small_distilled_patch16_224_imagenet (keras_hub DeiTBackbone)"
INPUT_PX = 224
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

PRESET = "deit_small_distilled_patch16_224_imagenet"
BATCH = 64
PEAK_LR = 1e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.05
CROP_FRAC = 0.50        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.02       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
WORKERS = 7
STOP_MARGIN = 60
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess(img, train, rng=None):
    """PIL image (decoded at full size) -> (INPUT_PX, INPUT_PX, 3) uint8."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s
    cx = cy = s / 2.0
    if train:
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        outer = int(math.ceil(side * 1.415)) + 4
        ox0 = int(round(cx - outer / 2.0))
        oy0 = int(round(cy - outer / 2.0))
        patch = img.crop((ox0, oy0, ox0 + outer, oy0 + outer))
        patch = patch.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
        pcx, pcy = cx - ox0, cy - oy0
        half = side / 2.0
        out = patch.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                           box=(pcx - half, pcy - half, pcx + half, pcy + half))
    else:
        half = side / 2.0
        out = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                         box=(cx - half, cy - half, cx + half, cy + half))
    x = np.asarray(out, dtype=np.uint8)
    if train:
        if rng.integers(0, 2):
            x = x[:, ::-1]
        if rng.integers(0, 2):
            x = x[::-1]
    return np.ascontiguousarray(x)


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=32):
    rng = np.random.default_rng(0)
    pending = deque()

    def rows():
        while True:
            order = rng.permutation(n_rows)
            for lo in range(0, n_rows - BATCH + 1, BATCH):
                yield order[lo:lo + BATCH]

    source = rows()
    while True:
        while len(pending) < ahead:
            pending.append(pool.apply_async(_load_batch, (next(source),)))
        yield pending.popleft().get()


def masked_mse(y_true, y_pred):
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def build_model(answer_means):
    import keras
    import keras_hub
    from keras import ops

    class TokenPool(keras.layers.Layer):
        """(n, T, d) tokens -> [class token, distillation token, mean of patch tokens]."""

        def call(self, t):
            t = ops.cast(t, "float32")
            if len(t.shape) == 2:
                return t
            return ops.concatenate([t[:, 0], t[:, 1], ops.mean(t[:, 2:], axis=1)], axis=-1)

    try:
        backbone = keras_hub.models.DeiTBackbone.from_preset(PRESET, dtype="mixed_bfloat16")
    except Exception:
        backbone = keras_hub.models.DeiTBackbone.from_preset(PRESET)

    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    mean = [255.0 * m for m in IMAGENET_MEAN]
    var = [(255.0 * s) ** 2 for s in IMAGENET_STD]
    x = keras.layers.Normalization(mean=mean, variance=var, dtype="float32", name="imagenet_norm")(inp)
    feats = backbone(x)
    if isinstance(feats, dict):
        feats = feats.get("sequence_output", list(feats.values())[0])
    x = TokenPool(dtype="float32", name="token_pool")(feats)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.1)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="deit_small_votes")


def _dihedral(x):
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        views.append(r)
        views.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(views, axis=0))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    model = build_model(ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY,
                                 global_clipnorm=1.0)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "embedding", "token"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=masked_mse)

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y = next(feed)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
