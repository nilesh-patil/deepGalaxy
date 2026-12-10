"""Rung: a vision transformer (ImageNet-pretrained DeiT-Small, distilled) in place of ConvNeXtTiny.

One named step from the best rung so far (f9fb1a8ae2cb): the backbone is swapped for the
keras_hub DeiTBackbone with the weight set "deit_small_distilled_patch16_224_imagenet". Everything
else stays as it was: the PIL draft-mode loader (full rotations, flips, crop jitter), the masked
MSE on vote fractions with sigmoid outputs, AdamW with a wall-clock cosine schedule, and the
8-view dihedral test-time average.

Why this step: the ladder needs a transformer rung, and the recent paper of this data collection
puts its transformer-style model (MaxViT-Tiny) level with or ahead of the best convnets. The
previous rung ran at about 480 images/s. ConvNeXt's depthwise convolutions use the GPU poorly,
but a ViT is almost all large matrix products, so DeiT-Small (22M parameters) at 224 px should run
close to the loader limit and see about as many images in the budget.

Differences that come with the family, and nothing else:
  * INPUT_PX = 224: the weight set has position embeddings for a 14 x 14 grid of 16 px patches.
    The loader decodes at half size (212 px) as before and resizes the crop to 224.
  * The backbone returns tokens: class token, distillation token, then 196 patch tokens. The head
    concatenates the mean of the two special tokens with the mean of the patch tokens, then the
    same LayerNorm -> dropout 0.2 -> 30 sigmoid outputs as before.
  * The input is normalised in the model with the ImageNet mean and standard deviation that the
    DeiT weights were trained with (the image arrives as 0..255 RGB).
  * Peak learning rate 1e-4 (the paper's value), with a slightly longer warm-up as usual for ViTs.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "ImageNet-pretrained DeiT-Small distilled vision transformer instead of ConvNeXtTiny (224 px forced by its position embeddings), same loader, masked MSE and TTA"
CATEGORY = "architecture"
FAMILY = "transformer"
PRETRAINED = "imagenet: deit_small_distilled_patch16_224_imagenet (keras_hub DeiTBackbone)"
INPUT_PX = 224
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

PRESET = "deit_small_distilled_patch16_224_imagenet"
PATCH = 16
BATCH = 64
PEAK_LR = 1e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.06
CROP_FRAC = 0.83        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.03       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
WORKERS = 7
STOP_MARGIN = 60        # seconds kept for compiling the prediction step and returning
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess(img, train, rng=None):
    """PIL image -> (INPUT_PX, INPUT_PX, 3) uint8."""
    try:
        img.draft("RGB", (212, 212))
    except Exception:
        pass
    if img.mode != "RGB":
        img = img.convert("RGB")
    from PIL import Image

    s = img.size[0]
    side = CROP_FRAC * s
    cx = cy = s / 2.0
    if train:
        img = img.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.BILINEAR)
        side *= 1.0 + float(rng.uniform(-SCALE_JITTER, SCALE_JITTER))
        cx += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
        cy += float(rng.uniform(-SHIFT_FRAC, SHIFT_FRAC)) * s
    half = side / 2.0
    box = (cx - half, cy - half, cx + half, cy + half)
    img = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR, box=box)
    x = np.asarray(img, dtype=np.uint8)
    if train:
        if rng.integers(0, 2):
            x = x[:, ::-1]
        if rng.integers(0, 2):
            x = x[::-1]
    return np.ascontiguousarray(x)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=32):
    """Shuffled batches for ever, with at most ``ahead`` of them being prepared at any time."""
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
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def build_model(answer_means):
    import keras
    import keras_hub
    from keras import ops

    n_patches = (INPUT_PX // PATCH) ** 2

    class TokenPool(keras.layers.Layer):
        """(n, tokens, d) -> (n, 2d): mean of the special tokens next to the mean of the patch tokens."""

        def call(self, x):
            n_special = x.shape[1] - n_patches
            if n_special < 1:
                n_special = 1
            special = ops.mean(x[:, :n_special, :], axis=1)
            patches = ops.mean(x[:, n_special:, :], axis=1)
            return ops.concatenate([special, patches], axis=-1)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], 2 * input_shape[-1])

    backbone = keras_hub.models.DeiTBackbone.from_preset(PRESET)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    mean = np.array(IMAGENET_MEAN, np.float32) * 255.0
    var = (np.array(IMAGENET_STD, np.float32) * 255.0) ** 2
    x = keras.layers.Normalization(mean=mean, variance=var, name="imagenet_norm")(inp)
    tokens = backbone(x)
    if isinstance(tokens, dict):
        tokens = tokens.get("sequence_output", next(iter(tokens.values())))
    x = TokenPool(name="token_pool")(tokens)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="deit_small_votes")


def _dihedral(x):
    """(n, h, w, c) -> (8n, h, w, c): the 8 flips / quarter turns of a square image."""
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

    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "token", "position"])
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

    # compile the prediction step now, while the budget still has room for it
    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
