"""A modern transfer-learning rung: an ImageNet-pretrained EfficientNetV2B0 fine-tuned at 224 px.

Compared with the 2018 rungs, this file changes how the budget is used and which network is used.
The loss stays a masked mean squared error on the vote fractions, so a later rung can swap in the
vote-count likelihood as a single named step.

* Backbone: keras.applications.EfficientNetV2B0 with weights="imagenet". It has its own rescaling
  layer, so it takes pixels in 0..255. Global average pooling, dropout 0.2, and 30 logits.
* Head: a softmax over the answers of each question. Each question's fractions then sum to one,
  as the targets do. The outputs stay in 0..1.
* Input pipeline: the loader processes decode the full 424 px jpeg, take the central 360 px box
  and resize it to 248 px with PIL (one call). They ship uint8 batches. On the GPU, inside the
  model, the image gets random horizontal and vertical flips, a rotation by any angle with
  reflected edges, and a random 224 px crop. The network sees a field of about 325 px of the
  original image.
* Optimisation: AdamW with weight decay 0.02, batch 64, mixed_float16, and a float32 head. The
  learning rate warms up linearly over 300 steps, then follows a cosine to almost zero over the
  wall-clock budget. The late low learning rate also lets the batch-norm running averages catch
  up with the weights.
* Prediction: the central 224 px crop. The result is the mean over the 8 flips and quarter turns
  of the image. The prediction step is compiled inside the budget.
"""

import math
import multiprocessing
import os
from collections import deque

import numpy as np
from PIL import Image

IDEA = ("ImageNet-pretrained EfficientNetV2B0 fine-tuned at 224 px (full-jpeg loader, GPU rotation/flip/crop, "
        "AdamW + warmup-cosine on wall clock, per-question softmax, 8-view dihedral TTA), loss still masked MSE")
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications EfficientNetV2B0 weights='imagenet'"
INPUT_PX = 224
LOSS = "mean squared error on the vote fractions of asked questions (per-question softmax outputs)"

BATCH = 64
LOAD_PX = 248          # side of the uint8 image shipped by the loaders (before rotation and the random crop)
CROP_PX = 224          # side the network sees
BOX_FRAC = 360 / 424   # central box of the original image that is kept
PEAK_LR = 5e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 0.02
WARMUP_STEPS = 300
RESERVE = 60           # seconds kept at the end for stopping the loaders and compiling the prediction step
WORKERS = 6


def load_image(img):
    """424 px PIL image -> central box resized to LOAD_PX, uint8 (LOAD_PX, LOAD_PX, 3)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    bw, bh = w * BOX_FRAC, h * BOX_FRAC
    box = ((w - bw) / 2, (h - bh) / 2, (w + bw) / 2, (h + bh) / 2)
    out = img.resize((LOAD_PX, LOAD_PX), Image.Resampling.BILINEAR, box=box)
    return np.asarray(out, dtype=np.uint8)


# --- loader processes ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    x = np.stack([load_image(_SPLIT.image(int(i))) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=20):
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

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def dihedral_views(x):
    """(n, s, s, 3) -> (8n, s, s, 3): the 4 quarter turns of the image and of its mirror image."""
    views = []
    for flip in (False, True):
        v = x[:, :, ::-1] if flip else x
        for k in range(4):
            views.append(np.rot90(v, k, axes=(1, 2)))
    return np.ascontiguousarray(np.concatenate(views))


def train(ctx):
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))

    import keras
    from keras import ops

    keras.utils.set_random_seed(0)
    sizes = [len(a) for a in ctx.questions.values()]
    assert sum(sizes) == 30

    class GroupSoftmax(keras.layers.Layer):
        """Softmax over each question's block of consecutive logits."""

        def __init__(self, sizes, **kwargs):
            super().__init__(**kwargs)
            self.sizes = list(sizes)

        def call(self, x):
            outs, i = [], 0
            for s in self.sizes:
                outs.append(ops.softmax(x[:, i:i + s], axis=-1))
                i += s
            return ops.concatenate(outs, axis=-1)

        def get_config(self):
            cfg = super().get_config()
            cfg["sizes"] = self.sizes
            return cfg

    # augmentation layers in float32, built before the mixed policy is switched on
    raw = keras.Input((LOAD_PX, LOAD_PX, 3), name="raw")
    a = keras.layers.RandomFlip("horizontal_and_vertical", name="flip")(raw)
    a = keras.layers.RandomRotation(0.5, fill_mode="reflect", name="rotate")(a)
    a = keras.layers.RandomCrop(CROP_PX, CROP_PX, name="crop")(a)

    keras.mixed_precision.set_global_policy("mixed_float16")
    base = keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet",
                                               input_shape=(CROP_PX, CROP_PX, 3), pooling="avg")
    cin = keras.Input((CROP_PX, CROP_PX, 3), name="image")
    h = base(cin)
    h = keras.layers.Dropout(0.2)(h)
    h = keras.layers.Dense(30, dtype="float32", name="logits")(h)
    out = GroupSoftmax(sizes, dtype="float32", name="fractions")(h)
    core = keras.Model(cin, out, name="effnetv2b0_gz")

    model = keras.Model(raw, core(a), name="train_model")
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR / WARMUP_STEPS, weight_decay=WEIGHT_DECAY)
    model.compile(optimizer=opt, loss=masked_mse,
                  metrics=[keras.metrics.MeanMetricWrapper(masked_mse, name="mse")])

    step = 0
    budget0 = None
    while ctx.time_left() > RESERVE:
        x, y = next(feed)
        left = ctx.time_left() - RESERVE
        if budget0 is None:
            budget0 = max(left, 1.0)
        p = min(max(1.0 - left / budget0, 0.0), 1.0)
        lr = PEAK_LR * min(1.0, (step + 1) / WARMUP_STEPS) * 0.5 * (1.0 + math.cos(math.pi * p))
        opt.learning_rate = max(lr, MIN_LR)
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["mse"]))
        step += 1
    pool.terminate()

    o = (LOAD_PX - CROP_PX) // 2

    def predict(images):
        x = np.stack([load_image(im) for im in images])[:, o:o + CROP_PX, o:o + CROP_PX].astype(np.float32)
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        y = np.asarray(core.predict_on_batch(dihedral_views(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(y[:n], 0.0, 1.0).astype(np.float32)

    # compile the prediction step inside the budget
    predict([Image.new("RGB", (424, 424))])

    return {"predict": predict, "model": core}
