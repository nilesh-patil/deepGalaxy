"""Rung 2 of the ladder: a residual network done properly, everything else as in rung 0.

Starting point: rung 0 (34583a1e21f7, the 2018 plain convnet, validation RMSE 0.2290). The
image pipeline, the loader processes, the loss, the optimiser, the batch size and the training
loop are copied from it. The ONE step is the network.

Rung 0 is a stack of unpadded convolutions with batch normalisation in front of each block,
dropout 0.25 behind every block (kept on at prediction time, averaged over 50 passes), L1
penalties, biases starting at one, no ReLU in the first block and a 1x1 map at the end with
two large dense layers. This rung replaces it with a ResNet-18-shaped network built the way
residual networks are built today:
* a 3x3 stem at full 75 px resolution (32 filters), then four stages of two basic residual
  blocks each, widths 48 / 96 / 192 / 384, strides 1 / 2 / 2 / 2 (75 -> 38 -> 19 -> 10 px);
* 'same' padding, convolutions without biases, batch normalisation after every convolution
  with momentum 0.9 (the default 0.99 lags behind the weights over a short run), the last
  batch norm of each block starting at zero gamma so each block starts as an identity;
  1x1 projection shortcuts where the shape changes;
* global average pooling and a single 30-unit sigmoid output layer; no dropout, no weight
  penalties, so the prediction is one deterministic pass instead of a 50-pass dropout average.
About 6.3M parameters, close to rung 0 (5.2M) and rung 1 (5.8M), so the step measures the
architecture, not its size. The GPU step is far below the loader's limit (about 300 images/s),
so the two rungs see about the same number of images.

Kept from rung 0: central 250 px crop, resize to 75 px, adaptive histogram equalisation,
random flips and a 0-45 degree rotation; mean squared error over the answers of questions that
were asked; Adam at 1e-3 constant, batch 64; float32.

Small engineering detail: training stops with 25 s left and the prediction step is compiled
once on the padded shape before returning, so the first call to predict is fast.
"""

import multiprocessing
import os
from collections import deque

import numpy as np
from skimage.exposure import equalize_adapthist
from skimage.transform import resize, rotate

IDEA = "rung 2: a ResNet-18-style residual network from scratch (BN momentum 0.9, zero-init residual gamma, GAP, no dropout) in place of the 2018 plain convnet; 2018 pipeline, MSE and Adam 1e-3 kept"
CATEGORY = "architecture"
FAMILY = "resnet-densenet"
PRETRAINED = "none"
INPUT_PX = 75
LOSS = "mean squared error on the vote fractions of asked questions"

BATCH = 64
LR = 1e-3
SPREAD = 125           # half-width of the central crop taken from the 424 px image
WORKERS = 7            # loader processes
WIDTHS = (48, 96, 192, 384)
STRIDES = (1, 2, 2, 2)
BLOCKS_PER_STAGE = 2
STEM = 32
BN_MOMENTUM = 0.9
STOP_MARGIN = 25       # seconds left when training stops (prediction compile happens after)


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


def build_resnet(input_shape=(INPUT_PX, INPUT_PX, 3), n_outputs=30):
    import keras
    from keras import layers

    def conv(filters, kernel, stride=1):
        return layers.Conv2D(filters, kernel, strides=stride, padding="same", use_bias=False,
                             kernel_initializer="he_normal")

    def bn(zero=False):
        return layers.BatchNormalization(momentum=BN_MOMENTUM,
                                         gamma_initializer="zeros" if zero else "ones")

    def block(x, filters, stride):
        shortcut = x
        y = conv(filters, 3, stride)(x)
        y = bn()(y)
        y = layers.Activation("relu")(y)
        y = conv(filters, 3, 1)(y)
        y = bn(zero=True)(y)
        if stride != 1 or x.shape[-1] != filters:
            shortcut = conv(filters, 1, stride)(x)
            shortcut = bn()(shortcut)
        y = layers.Add()([y, shortcut])
        return layers.Activation("relu")(y)

    inp = layers.Input(shape=input_shape, name="image")
    x = layers.Rescaling(2.0, offset=-1.0)(inp)  # equalised image in 0..1 -> -1..1
    x = conv(STEM, 3, 1)(x)
    x = bn()(x)
    x = layers.Activation("relu")(x)
    for filters, stride in zip(WIDTHS, STRIDES):
        for b in range(BLOCKS_PER_STAGE):
            x = block(x, filters, stride if b == 0 else 1)
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(n_outputs, activation="sigmoid", name="output-layer", dtype="float32")(x)
    return keras.Model(inp, out, name="RESNET18_75PX")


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
    model = build_resnet()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss=masked_mse,
                  metrics=[keras.metrics.MeanMetricWrapper(masked_mse, name="mse")])
    while ctx.time_left() > STOP_MARGIN:
        x, y = next(feed)
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)
        ctx.step(len(x), float(logs["mse"]))
    pool.terminate()

    def predict(images):
        x = np.stack([preprocess(im, False) for im in images])
        n = len(x)
        if n < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        out = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        return np.clip(out[:n], 0.0, 1.0)

    # compile the prediction step on the padded shape before the clock runs out
    model.predict_on_batch(np.zeros((BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    return {"predict": predict, "model": model}
