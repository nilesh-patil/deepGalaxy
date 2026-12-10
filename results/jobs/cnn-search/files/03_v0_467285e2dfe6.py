"""Rung: a modern convnet with ImageNet weights, fed fast enough to keep the GPU busy.

One named step from rung 0 (34583a1e21f7): the 2018 network and its 75 px image pipeline are swapped
for an ImageNet-pretrained EfficientNetV2B0 (keras.applications) that sees 160 px images. The loss
stays the same, mean squared error on the vote fractions of the questions that were asked, so a
later rung can add the vote-count losses on top of this one and the difference can be read off.

Why the pipeline had to change along with the backbone: rung 0 was limited by the CPU (about 300
images/s, most of it spent on skimage resize, adaptive histogram equalisation and rotation of a
full 424 px decode). Here each loader process:
  * decodes the jpeg at half size with PIL's draft mode (424 -> 212 px, cheap),
  * rotates it by a random angle from 0 to 360 degrees (PIL, bilinear),
  * takes a central crop of about 83% of the frame (about 352 px of the original), with a small
    random shift and scale jitter, and resizes it to 160 px in the same PIL call,
  * flips it at random, and sends back uint8.
No histogram equalisation; EfficientNetV2 does its own input scaling (include_preprocessing).

Training: AdamW (weight decay 0.05), batch 64, mixed_float16 with a float32 output layer. The
learning rate has a short warm-up and then follows a cosine decay to zero, driven by the wall
clock, so the schedule fits whatever budget ctx.train_seconds gives (and the batch-norm running
averages catch up while the rate goes to zero). Head: global average pool, dropout 0.2, 30 sigmoid
outputs with their biases started at the training mean of each answer.
Prediction: dropout off, mean over the 8 flips/quarter-turns of the square image (one compiled
batch of 8 x 64 images).
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "ImageNet-pretrained EfficientNetV2B0 at 160 px with a fast PIL draft-mode loader (full rotations, flips, crop jitter) instead of the 2018 convnet and pipeline; same masked MSE loss"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: EfficientNetV2B0 (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 4e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
CROP_FRAC = 0.83        # side of the central crop as a fraction of the full frame
SHIFT_FRAC = 0.03       # random shift of the crop centre (fraction of the frame)
SCALE_JITTER = 0.06     # random relative change of the crop side
WORKERS = 7
STOP_MARGIN = 45        # seconds kept for compiling the prediction step and returning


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

    backbone = keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="effnetv2b0_gz")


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
