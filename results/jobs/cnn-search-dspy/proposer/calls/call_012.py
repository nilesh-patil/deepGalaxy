"""Rung: the first jump to current practice. An ImageNet-pretrained modern convnet replaces the 2018 network.

The named step is the backbone: keras.applications ConvNeXtTiny with weights="imagenet", fine-tuned end
to end at 160 px. The loss is kept the same as in the 2018 rungs: mean squared error on sigmoid outputs,
over the answers of the questions that were asked. A later rung can then change only the loss (vote
counts, per-question softmax) and the two effects can be told apart.

Other changes are needed to make this backbone usable inside the budget. They are not the point of the rung:
* Input pipeline. The 2018 pipeline (skimage resize plus adaptive histogram equalisation) delivers about
  300 images/s, which is below what this network consumes. Instead, the jpeg is decoded at half size with
  PIL draft mode (212 px). It is rotated by a random angle (0-360 degrees). A random crop of 136-148 px is
  taken around the centre, covering the central ~270-300 px of the original. The crop is kept inside the
  rotated image, so there are no empty corners. It is resized to 160 px and flipped at random. All of this
  runs in PIL inside 6 spawned loader processes, which return uint8 arrays.
* ConvNeXt uses LayerNorm, not BatchNorm, so the running-average lag under a changing learning rate does not
  apply. The model's own preprocessing layer takes 0..255 input.
* AdamW (weight decay 0.05) with a short linear warm-up, then cosine decay over the wall-clock budget
  (scheduled from ctx.time_left(), so the 7200 s run stretches the same schedule).
* mixed_float16, with the head in float32. The output bias starts at logit(mean answer fraction).
* No dropout averaging. The test-time average is over the 8 flips and 90-degree rotations of a central crop.
* The prediction step is compiled once before training, so prediction is fast from the first call.
"""

import math
import multiprocessing
import os
import time
from collections import deque

import numpy as np

IDEA = "ImageNet-pretrained ConvNeXtTiny at 160 px replaces the 2018 convnet (same masked MSE), fast PIL loader, 8-way flip/rot TTA"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny weights='imagenet'"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (30 sigmoid outputs), unasked cells masked"

BATCH = 64
BASE = 212            # decode size (half of 424 via jpeg draft mode)
CROP_MIN = 136.0      # training crop side in BASE pixels
CROP_MAX = 148.0
SAFE_HALF = 74.5      # half-side + offset must stay below 106/sqrt(2) so a rotated image leaves no empty corner
EVAL_CROP = 144.0
PEAK_LR = 2e-4
MIN_LR_FRAC = 0.02
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.03
WORKERS = 6
RESERVE = 15.0        # seconds left on the clock when training stops


# ---------------------------------------------------------------- image preprocessing (PIL only)
def _decode(img):
    from PIL import Image

    try:
        img.draft("RGB", (BASE, BASE))
    except Exception:
        pass
    img = img.convert("RGB")
    if img.size != (BASE, BASE):
        img = img.resize((BASE, BASE), Image.Resampling.BILINEAR, reducing_gap=2.0)
    return img


def preprocess_train(img, rng):
    from PIL import Image

    img = _decode(img)
    img = img.rotate(float(rng.uniform(0.0, 360.0)), resample=Image.Resampling.BILINEAR)
    half = float(rng.uniform(CROP_MIN, CROP_MAX)) / 2.0
    room = max(SAFE_HALF - half, 0.0)
    dx, dy = rng.uniform(-room, room, 2)
    c = BASE / 2.0
    box = (c - half + dx, c - half + dy, c + half + dx, c + half + dy)
    img = img.resize((INPUT_PX, INPUT_PX), Image.Resampling.BILINEAR, box=box)
    x = np.asarray(img, dtype=np.uint8)
    if rng.random() < 0.5:
        x = x[:, ::-1]
    return np.ascontiguousarray(x)


def preprocess_eval(img):
    from PIL import Image

    img = _decode(img)
    c, half = BASE / 2.0, EVAL_CROP / 2.0
    img = img.resize((INPUT_PX, INPUT_PX), Image.Resampling.BILINEAR, box=(c - half, c - half, c + half, c + half))
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------- loader processes
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess_train(_SPLIT.image(int(i)), rng) for i in rows])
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


# ---------------------------------------------------------------- model and loss
def masked_mse(y_true, y_pred):
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def build_model(answer_means):
    import keras

    keras.mixed_precision.set_global_policy("mixed_float16")
    base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet",
                                           input_shape=(INPUT_PX, INPUT_PX, 3), pooling="avg")
    inp = keras.Input((INPUT_PX, INPUT_PX, 3), name="image")
    x = base(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    head = keras.layers.Dense(30, activation="sigmoid", dtype="float32", name="answers",
                              kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02))
    out = head(x)
    model = keras.Model(inp, out, name="convnext_tiny_gz")
    p = np.clip(np.nan_to_num(np.asarray(answer_means, np.float64), nan=0.5), 0.01, 0.99)
    head.bias.assign(np.log(p / (1.0 - p)).astype(np.float32))
    return model


def lr_at(progress):
    if progress < WARMUP_FRAC:
        return PEAK_LR * max(progress / WARMUP_FRAC, 0.01)
    q = min(1.0, (progress - WARMUP_FRAC) / (1.0 - WARMUP_FRAC))
    return PEAK_LR * (MIN_LR_FRAC + (1.0 - MIN_LR_FRAC) * 0.5 * (1.0 + math.cos(math.pi * q)))


# ---------------------------------------------------------------- training
def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    model = build_model(ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
    model.compile(optimizer=opt, loss=masked_mse)

    # compile the prediction step now, inside the training budget
    model.predict_on_batch(np.zeros((BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    t_start = None
    horizon = None
    while ctx.time_left() > RESERVE:
        x, y = next(feed)
        if t_start is not None:
            opt.learning_rate = lr_at((time.monotonic() - t_start) / horizon)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        loss = float(logs["loss"])
        ctx.step(len(x), loss)
        if t_start is None:  # the first step carried the compilation; the schedule starts after it
            t_start = time.monotonic()
            horizon = max(ctx.time_left() - RESERVE, 1.0)
    pool.terminate()

    def predict(images):
        outs = []
        for lo in range(0, len(images), BATCH):
            chunk = images[lo:lo + BATCH]
            x = np.stack([preprocess_eval(im) for im in chunk]).astype(np.float32)
            n = len(x)
            if n < BATCH:
                x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
            total = np.zeros((BATCH, 30), np.float64)
            for k in range(4):
                r = np.rot90(x, k, axes=(1, 2))
                for flip in (False, True):
                    v = r[:, :, ::-1] if flip else r
                    total += np.asarray(model.predict_on_batch(np.ascontiguousarray(v)), np.float64)
            outs.append(np.clip(total / 8.0, 0.0, 1.0)[:n])
        return np.concatenate(outs).astype(np.float32)

    return {"predict": predict, "model": model}
