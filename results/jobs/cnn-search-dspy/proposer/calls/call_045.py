"""Rung 2 of the ladder: the backbone step. Rung 0's pipeline, with the 2018 convnet replaced by an
ImageNet-pretrained ConvNeXtTiny.

Starting point: candidate 34583a1e21f7 (rung 0, the 2018 plain convnet, validation RMSE 0.2290).

What stays exactly as in rung 0:
* The 2018 image pipeline in 7 spawn loader processes: central 250 px crop, resize to 75 px,
  adaptive histogram equalisation, random flips and a 0-45 degree rotation. Prediction uses the
  same crop, resize and equalisation without augmentation.
* Mean squared error over the answers of questions that were asked (NaN targets are masked).
* Adam, batch 64, constant learning rate, no schedule.
* Sigmoid outputs, dropout 0.25 left on at prediction time, and the mean of 50 dropout passes.

The one step: the network.
* keras.applications.ConvNeXtTiny(weights="imagenet", include_top=False, pooling="avg") at the
  same 75 px input. Its built-in preprocessing expects 0-255 RGB, and the 2018 pipeline yields 0..1
  floats, so a Rescaling(255) layer sits in front of it.
* Head: LayerNorm on the 768 pooled features (the final norm that keras' ConvNeXt only applies in
  its include_top branch), then always-on dropout 0.25, then Dense(30, sigmoid) in float32.
* The 2018 L1/L2 weight penalties belonged to the 2018 layers and are gone.

Necessary companion of a pretrained encoder:
* Learning rate 1e-4 instead of 1e-3, because Adam at 1e-3 wrecks pretrained ConvNeXt weights.

Prediction:
* Dropout now lives only in the head, so the backbone runs once per image. The 50 dropout passes
  are run over the tiled features through the small head. This is the same estimator as 50 full
  passes, and much cheaper.

Expected behaviour:
* The loader still limits throughput (about 300 images/s), so the GPU is mostly idle.
* The next rungs should replace the loader (fast PIL decode, tight full-res crop, larger input)
  and the schedule (warm-up + cosine, EMA, layer-wise decay), one at a time.
* Float32 throughout: the network is fed by the CPU, not limited by the GPU.
"""

import multiprocessing
import os
from collections import deque

import numpy as np
from skimage.exposure import equalize_adapthist
from skimage.transform import resize, rotate

IDEA = "rung 2: rung 0 with the 2018 convnet replaced by an ImageNet-pretrained ConvNeXtTiny (same 75 px 2018 pipeline, MSE, dropout averaging; Adam LR 1e-4 for fine-tuning)"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications, weights='imagenet')"
INPUT_PX = 75
LOSS = "mean squared error on the vote fractions of asked questions"

BATCH = 64
LR = 1e-4
SPREAD = 125           # half-width of the central crop taken from the 424 px image
PREDICT_PASSES = 50    # dropout stays on at prediction time; the prediction is the mean of this many passes
DROPOUT = 0.25
WORKERS = 7            # loader processes
STOP_MARGIN = 60.0     # seconds kept for the prediction warm-up and returning


def preprocess(img, train, rng=None):
    """Central 250 px crop -> 75 px -> adaptive histogram equalisation (+ flips and a 0-45 degree rotation)."""
    x = np.asarray(img)
    c = x.shape[0] // 2
    x = x[c - SPREAD:c + SPREAD, c - SPREAD:c + SPREAD, :]
    x = resize(x, (INPUT_PX, INPUT_PX))
    x = equalize_adapthist(x)
    if train:
        state = int(rng.integers(0, 4))
        if state in (1, 3):
            x = np.fliplr(x)
        if state in (2, 3):
            x = np.flipud(x)
        x = rotate(x, int(rng.integers(0, 45)), mode="reflect")
    return np.ascontiguousarray(x, dtype=np.float32)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=24):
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


def build_models(n_outputs=30):
    """Returns (full model, feature model, head model); the three share their weights."""
    import keras
    from keras import layers

    class AlwaysDropout(layers.Dropout):
        """Dropout that stays on at prediction time, without switching other layers into training mode."""

        def call(self, inputs, training=None):
            return super().call(inputs, training=True)

    base = keras.applications.ConvNeXtTiny(
        weights="imagenet", include_top=False, pooling="avg",
        input_shape=(INPUT_PX, INPUT_PX, 3))

    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3), name="image")
    x = layers.Rescaling(255.0)(inp)          # the 2018 pipeline gives 0..1; ConvNeXt expects 0..255
    x = base(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="head_norm")(x)
    features = keras.Model(inp, x, name="features")

    f_in = keras.Input(shape=(x.shape[-1],), name="pooled")
    h = AlwaysDropout(DROPOUT)(f_in)
    h = layers.Dense(n_outputs, activation="sigmoid", dtype="float32", name="output_layer")(h)
    head = keras.Model(f_in, h, name="head")

    full = keras.Model(inp, head(features(inp)), name="convnext_tiny_gz")
    return full, features, head


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))
    model, features, head = build_models()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss=masked_mse)
    while ctx.time_left() > STOP_MARGIN:
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images])
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        feats = np.asarray(features.predict_on_batch(x), dtype=np.float32)
        tiled = np.tile(feats, (PREDICT_PASSES, 1))  # dropout lives only in the head
        out = np.asarray(head.predict_on_batch(tiled), dtype=np.float64)
        out = out.reshape(PREDICT_PASSES, BATCH, -1).mean(0)
        return np.clip(out[:n], 0.0, 1.0).astype(np.float32)

    # compile both prediction steps with their fixed shapes before the clock runs out
    blank = np.zeros((INPUT_PX, INPUT_PX, 3), np.float32)
    features.predict_on_batch(np.zeros((BATCH, INPUT_PX, INPUT_PX, 3), np.float32))
    head.predict_on_batch(np.zeros((BATCH * PREDICT_PASSES, int(features.output.shape[-1])), np.float32))
    del blank

    return {"predict": predict, "model": model}
