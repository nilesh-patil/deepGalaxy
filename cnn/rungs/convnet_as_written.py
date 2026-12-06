"""The plain convnet of 2018 exactly as written: ``convnet.py`` with the penalty on layer outputs left ON.

This file is not a rung. It is run once, for the full budget, to put on record that the network as
written does not learn. Everything below is the text of ``convnet.py``.

Rung 0 of the ladder: the plain convnet of 2018 (``model_convnet.py`` in this repo).

What is kept: the layer list of ``get_convnet`` exactly as written. Seven blocks of unpadded
convolutions (8 filters of 6x6, then pairs of 16, 32, 64, 128, 256 and 512 filters, four of the
pairs ending in a stride of 2), batch normalisation in front of every block, dropout 0.25 behind
every block and left on at prediction time, L1 1e-5 on kernels and biases, 'he_normal' kernels and
biases starting at one, a 1024-unit dense layer and the single-output classifier module of the
2018 ``utils.py`` (batch norm, 2408 units with L2 1e-4, dropout, sigmoid outputs). The first block
has no ReLU; that is how the file was written. With a 75 px input the last convolution leaves a
1x1 map, so there is no pooling or flattening layer.

What changes, and why:
* Keras 3 on the JAX backend instead of the Keras 2 stack of 2018.
* 30 sigmoid outputs (the 10 questions of this data release) instead of the 37 Kaggle columns,
  and a final ``Reshape`` instead of expanding the labels to (1, 1, 37) as the 2018 generator did.
* ``Dropout(...)(x, training=True)`` kept dropout on at prediction time in 2018 and touched nothing
  else. In Keras 3 the same call also switches every later layer into training mode, so batch
  normalisation would use batch statistics while predicting. ``AlwaysDropout`` (from the DenseNet
  port) keeps the 2018 behaviour.
* The 2018 file also puts a penalty on every layer's outputs (``activity_regularizer``). It is
  off here, as in the DenseNet port, where the same kind of penalty swamped the error term and
  the network did not learn. ``ACTIVITY_PENALTY = True`` gives the network exactly as written.

The 2018 repo has no training script for this model, so the recipe is the one the DenseNet
baseline uses now: central 250 px crop, resize to 75 px, adaptive histogram equalisation, random
flips and a 0-45 degree rotation; mean squared error over the answers of questions that were
asked; Adam at 1e-3, batch 64; the prediction is the mean of 50 passes with dropout on.
"""

import multiprocessing
import os
from collections import deque

import numpy as np
from skimage.exposure import equalize_adapthist
from skimage.transform import resize, rotate

IDEA = "outside the ladder: the 2018 plain convnet exactly as written, penalty on layer outputs ON (75 px, MSE, Adam 1e-3, dropout averaging)"
CATEGORY = "architecture"
FAMILY = "plain-cnn"
PRETRAINED = "none"
INPUT_PX = 75
LOSS = "mean squared error on the vote fractions of asked questions, plus the 2018 L1/L2 penalties on weights and on layer outputs"

BATCH = 64
LR = 1e-3
SPREAD = 125           # half-width of the central crop taken from the 424 px image
PREDICT_PASSES = 50    # dropout stays on at prediction time; the prediction is the mean of this many passes
PASSES_PER_CALL = 10
WORKERS = 7            # loader processes
ACTIVITY_PENALTY = True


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
    while ctx.time_left() > 10:
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)  # loss = MSE + the penalties on weights
        ctx.step(len(x), float(logs["mse"]))
    pool.terminate()

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images])
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        tiled = np.tile(x, (PASSES_PER_CALL, 1, 1, 1))
        total = np.zeros((BATCH, 30), np.float64)
        for _ in range(PREDICT_PASSES // PASSES_PER_CALL):
            total += np.asarray(model.predict_on_batch(tiled)).reshape(PASSES_PER_CALL, BATCH, 30).sum(0)
        return (total / PREDICT_PASSES)[:n]

    return {"predict": predict, "model": model}
