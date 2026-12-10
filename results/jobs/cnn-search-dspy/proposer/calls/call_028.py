"""Rung 0 with a fast image loader: the 2018 plain convnet, fed by PIL instead of scikit-image.

Rung 0 (34583a1e21f7, validation RMSE 0.2290) is limited by its loader, not by the GPU. Its
7 loader processes deliver about 290 images/s. A training step of 64 images takes 0.011 s on
the GPU, so the GPU could take about 5000 images/s. Most of the CPU time goes to decoding the
full 424 px jpeg, scikit-image's float resize and rotate, and adaptive histogram equalisation.
In 20 minutes the network saw 343k images, about two passes over the training set.

The one step taken here is the input pipeline (CATEGORY "data"). The network, loss, optimiser,
batch size, crop, input size and dropout averaging are those of rung 0, copied verbatim.

The new pipeline works like this:
* The jpeg is decoded at half size with PIL's draft mode (424 px becomes 212 px), which costs a
  fraction of a full decode.
* One affine transform per image does the rotation, the optional mirror flip, the central crop
  and the resize together. It covers the same central 250 px field as rung 0 and maps it to
  150 px with bilinear sampling. A 2x2 box reduce then gives the 75 px input with
  anti-aliasing.
* Rotation is by any angle in 0-360 degrees, and a horizontal flip is applied half the time.
  Together these cover all eight dihedral views, which rung 0's flips plus a 0-45 degree
  rotation also reached. The rotated field (250 * sqrt(2) = 354 px) fits inside the 424 px
  image, so no edge filling is needed.
* There is no adaptive histogram equalisation. Pixels are scaled to 0..1, and the network's
  first batch normalisation standardises them, as before.
* Workers send uint8 batches, so less data crosses between processes. The main process
  converts them to float32.

Prediction uses the same pipeline without rotation or flip. It is still the mean of 50 passes
with dropout on.

This rung measures what the much higher image throughput alone is worth for the 2018 network.
Later rungs that change the backbone or the loss can then be read against a data pipeline
that is no longer the bottleneck.
"""

import multiprocessing
import os
from collections import deque

import numpy as np
from PIL import Image

IDEA = "rung 0 with the 2018 skimage pipeline replaced by a fast PIL loader (draft decode, one affine warp; same 250 px crop at 75 px, no histogram equalisation, any rotation angle + flips)"
CATEGORY = "data"
FAMILY = "plain-cnn"
PRETRAINED = "none"
INPUT_PX = 75
LOSS = "mean squared error on the vote fractions of asked questions, plus the 2018 L1/L2 penalties on weights"

BATCH = 64
LR = 1e-3
SPREAD = 125           # half-width of the central crop, in pixels of the 424 px image
PREDICT_PASSES = 50    # dropout stays on at prediction time; the prediction is the mean of this many passes
PASSES_PER_CALL = 10
WORKERS = 7            # loader processes
ACTIVITY_PENALTY = False
WARP_PX = 2 * INPUT_PX  # the affine warp samples at twice the input size, then a 2x2 box reduce


def preprocess(img, train, rng=None):
    """Draft decode at half size, then one affine warp (rotation, flip, central crop) and a box reduce to 75 px. Returns uint8."""
    try:
        img.draft("RGB", (212, 212))
    except Exception:
        pass
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    scale = w / 424.0
    cx, cy = w / 2.0, h / 2.0
    s = (2.0 * SPREAD * scale) / WARP_PX  # input pixels per warp pixel
    if train:
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        flip = -1.0 if rng.integers(0, 2) else 1.0
    else:
        theta, flip = 0.0, 1.0
    cos, sin = np.cos(theta), np.sin(theta)
    o = WARP_PX / 2.0
    a, b = s * cos * flip, -s * sin
    d, e = s * sin * flip, s * cos
    c = cx - a * o - b * o
    f = cy - d * o - e * o
    out = img.transform((WARP_PX, WARP_PX), Image.Transform.AFFINE, (a, b, c, d, e, f),
                        resample=Image.Resampling.BILINEAR)
    out = out.reduce(2)
    return np.asarray(out, dtype=np.uint8)


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, rng) for i in rows])
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows, ahead=48):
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
        x, y = pending.popleft().get()
        yield x.astype(np.float32) / 255.0, y


def build_convnet(input_shape=(INPUT_PX, INPUT_PX, 3), dropout_rate=0.25, regulizer_parameter=1e-5, n_outputs=30):
    import keras
    from keras.layers import Activation, BatchNormalization, Conv2D, Dense, Input, Reshape
    from keras.regularizers import l1, l2

    from baseline.densenet_port import AlwaysDropout

    def penalties(reg):
        return dict(kernel_regularizer=reg, bias_regularizer=reg,
                    activity_regularizer=reg if ACTIVITY_PENALTY else None,
                    kernel_initializer="he_normal", bias_initializer="ones")

    def conv(x, filters, kernel, stride):
        return Conv2D(filters=filters, kernel_size=(kernel, kernel), strides=(stride, stride),
                      **penalties(l1(regulizer_parameter)))(x)

    main_input = Input(shape=input_shape, name="Main-Input")
    x = BatchNormalization()(main_input)
    x = conv(x, 8, 6, 1)
    x = AlwaysDropout(dropout_rate)(x)
    for filters, kernel, second_stride in ((16, 3, 2), (32, 3, 2), (64, 2, 2), (128, 2, 1), (256, 2, 1), (512, 2, 2)):
        x = BatchNormalization()(x)
        x = conv(x, filters, kernel, 1)
        x = conv(x, filters, kernel, second_stride)
        x = Activation("relu")(x)
        x = AlwaysDropout(dropout_rate)(x)

    x = BatchNormalization()(x)
    x = Dense(1024, **penalties(l1(regulizer_parameter)))(x)
    x = Activation("relu")(x)
    x = AlwaysDropout(dropout_rate)(x)

    x = BatchNormalization()(x)
    # the single-output classifier module of the 2018 utils.py, with its own default of 1e-4
    x = BatchNormalization()(x)
    x = Dense(2408, **penalties(l2(1e-4)))(x)
    x = Activation("relu", name="features")(x)
    x = AlwaysDropout(dropout_rate)(x)
    x = Dense(n_outputs, activation="sigmoid", name="output-layer")(x)
    main_output = Reshape((n_outputs,))(x)
    return keras.models.Model(inputs=main_input, outputs=main_output, name="CONVNET")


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
    model = build_convnet()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss=masked_mse,
                  metrics=[keras.metrics.MeanMetricWrapper(masked_mse, name="mse")])
    tiled_shape = (PASSES_PER_CALL * BATCH, INPUT_PX, INPUT_PX, 3)
    while ctx.time_left() > 25:
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)  # loss = MSE + the penalties on weights
        ctx.step(len(x), float(logs["mse"]))
    pool.terminate()

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32) / 255.0
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        tiled = np.tile(x, (PASSES_PER_CALL, 1, 1, 1))
        total = np.zeros((BATCH, 30), np.float64)
        for _ in range(PREDICT_PASSES // PASSES_PER_CALL):
            total += np.asarray(model.predict_on_batch(tiled)).reshape(PASSES_PER_CALL, BATCH, 30).sum(0)
        return (total / PREDICT_PASSES)[:n]

    model.predict_on_batch(np.zeros(tiled_shape, np.float32))  # compile the prediction step once, now
    return {"predict": predict, "model": model}
