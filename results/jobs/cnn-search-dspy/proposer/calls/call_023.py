"""Rung 0 + fast loader: the 2018 plain convnet and recipe unchanged, only the image pipeline is replaced.

Measured on rung 0: the 2018 skimage pipeline (crop, skimage resize, adaptive histogram
equalisation, skimage rotate) in 7 loader processes delivers about 290 images/s, while a training
step of this small network takes 0.011 s per 64 images on the GPU (about 5800 images/s). In 20
minutes the network saw 343k images (two epochs), and its training loss (0.053) was still the same
as the validation MSE (0.229^2 = 0.052): it was not overfitting, it was starved of data.

The one step of this rung: an input pipeline that is not the bottleneck.
* The JPEG is decoded at half size with PIL's draft mode (424 -> 212 px), which is much cheaper
  than a full decode.
* The crop, the rotation and the resize are ONE PIL affine warp straight to 75x75 px: the same
  central 250 px field (of the 424 px frame) as in 2018, rotated by the same random 0-45 degrees.
  The rotated field is sampled from the real image around it (a 250 px square rotated by 45
  degrees reaches 177 px from the centre, inside the 212 px half-width), so no reflected edges.
* Random flips (left-right, up-down) as in 2018, on the small array.
* Adaptive histogram equalisation is dropped: it is the most expensive part of the 2018 pipeline
  and the network's first layer is a batch normalisation anyway. Pixels are scaled to 0..1.
* Workers send uint8 batches (4x less traffic between processes), converted to float32 in the
  main process; more batches are kept in flight.

Everything else is rung 0 as written: the network of ``get_convnet`` (dropout 0.25 left on at
prediction time, L1 1e-5 on kernels and biases, the 2018 classifier module, 30 sigmoid outputs),
masked mean squared error, Adam 1e-3 at batch 64 with a constant rate, and the mean of 50
dropout passes at prediction time. Prediction uses the same warp with no rotation and no flip.
"""

import multiprocessing
import os
from collections import deque

import numpy as np
from PIL import Image

IDEA = "rung 0 with a fast PIL loader (draft decode, one affine warp for crop+rotation+resize, no CLAHE) instead of the CPU-bound 2018 skimage pipeline; network and recipe unchanged"
CATEGORY = "engineering"
FAMILY = "plain-cnn"
PRETRAINED = "none"
INPUT_PX = 75
LOSS = "mean squared error on the vote fractions of asked questions, plus the 2018 L1/L2 penalties on weights"

BATCH = 64
LR = 1e-3
FIELD = 250 / 424      # the 2018 central 250 px crop, as a fraction of the frame
PREDICT_PASSES = 50    # dropout stays on at prediction time; the prediction is the mean of this many passes
PASSES_PER_CALL = 10
WORKERS = 7            # loader processes
AHEAD = 64             # batches in flight
ACTIVITY_PENALTY = False


def preprocess(img, train, rng=None):
    """Central 250/424 field, rotated by 0-45 degrees (training), warped to 75 px; uint8 (75, 75, 3)."""
    img.draft("RGB", (212, 212))
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    angle = float(rng.integers(0, 45)) if train else 0.0
    t = np.deg2rad(angle)
    cs, sn = np.cos(t), np.sin(t)
    k = FIELD * w / INPUT_PX          # input pixels per output pixel
    cx, cy = w / 2.0, h / 2.0
    o = 0.5 - INPUT_PX / 2.0          # output pixel centre relative to the output centre, at X = 0
    a, b = k * cs, -k * sn
    d, e = k * sn, k * cs
    c = cx + a * o + b * o
    f = cy + d * o + e * o
    out = img.transform((INPUT_PX, INPUT_PX), Image.Transform.AFFINE, (a, b, c, d, e, f),
                        resample=Image.Resampling.BILINEAR)
    x = np.asarray(out, dtype=np.uint8)
    if train:
        state = int(rng.integers(0, 4))
        if state in (1, 3):
            x = x[:, ::-1]
        if state in (2, 3):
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


def batches(pool, n_rows, ahead=AHEAD):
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
    while ctx.time_left() > 20:
        xb, y = next(feed)
        x = xb.astype(np.float32) * (1.0 / 255.0)
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)  # loss = MSE + the penalties on weights
        ctx.step(len(x), float(logs["mse"]))
    pool.terminate()

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images]).astype(np.float32) * (1.0 / 255.0)
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        tiled = np.tile(x, (PASSES_PER_CALL, 1, 1, 1))
        total = np.zeros((BATCH, 30), np.float64)
        for _ in range(PREDICT_PASSES // PASSES_PER_CALL):
            total += np.asarray(model.predict_on_batch(tiled)).reshape(PASSES_PER_CALL, BATCH, 30).sum(0)
        return (total / PREDICT_PASSES)[:n]

    # compile the prediction step with its one padded shape before returning
    model.predict_on_batch(np.zeros((BATCH * PASSES_PER_CALL, INPUT_PX, INPUT_PX, 3), np.float32))

    return {"predict": predict, "model": model}
