"""Rung 0 + one engineering step: the 2018 image pipeline is computed once into a RAM cache.

Rung 0 (the 2018 plain convnet) was limited by its loaders. Decoding a 424 px jpeg, cropping,
resizing and equalising it cost more than a training step (300 images/s against about 5800 images/s
the GPU could take). In 20 minutes it saw 343k images, about 2 epochs, and ended underfit: the
training MSE (0.053) was as high as the validation MSE.

The deterministic part of the 2018 pipeline does not change from one epoch to the next. That part
is the central 250 px crop, the resize to 75 px and the adaptive histogram equalisation. Here it
runs once per image in 7 loader processes and is stored as uint8 in RAM (172k x 75 x 75 x 3 =
2.9 GB). The random part (flips on both axes and a 0-45 degree rotation with reflected edges, in
the same order as in 2018) runs on the GPU as the first layers of the model. Those layers are
active only while training, so prediction sees what it saw in 2018.

Training starts as soon as the first 2048 images are cached and draws batches from the part
cached so far. While the cache is still being built, the number of images seen is capped at 4x
the images cached, so the early steps do not keep revisiting a small subset. After that the run
is limited by the GPU.

Everything else is rung 0 as it was: the network, the L1/L2 penalties, dropout 0.25 left on at
prediction time and averaged over 50 passes, masked mean squared error, Adam 1e-3, batch 64 and
float32.
"""

import multiprocessing
import threading
import time

import numpy as np
from skimage.exposure import equalize_adapthist
from skimage.transform import resize

IDEA = "rung 0 with its 2018 image pipeline cached once in RAM (flips + rotation moved to the GPU) so the budget goes to training, not jpeg decoding"
CATEGORY = "engineering"
FAMILY = "plain-cnn"
PRETRAINED = "none"
INPUT_PX = 75
LOSS = "mean squared error on the vote fractions of asked questions, plus the 2018 L1/L2 penalties on weights"

BATCH = 64
LR = 1e-3
SPREAD = 125           # half-width of the central crop taken from the 424 px image
PREDICT_PASSES = 50    # dropout stays on at prediction time; the prediction is the mean of this many passes
PASSES_PER_CALL = 10
WORKERS = 7            # loader processes that build the cache
CHUNK = 64             # images per loader task
MIN_CACHED = 2048      # start training once this many images are cached
REUSE_CAP = 4          # while the cache is being built: images seen <= REUSE_CAP * images cached
ACTIVITY_PENALTY = False


def preprocess(img):
    """The deterministic part of the 2018 pipeline: central 250 px crop -> 75 px -> adaptive histogram equalisation."""
    x = np.asarray(img)
    c = x.shape[0] // 2
    x = x[c - SPREAD:c + SPREAD, c - SPREAD:c + SPREAD, :]
    x = resize(x, (INPUT_PX, INPUT_PX))
    x = equalize_adapthist(x)
    return x


def to_uint8(x):
    return np.clip(np.rint(np.asarray(x, np.float64) * 255.0), 0, 255).astype(np.uint8)


# --- loader processes: each holds the training split and turns a list of row numbers into cached images ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _prep_chunk(rows):
    out = np.empty((len(rows), INPUT_PX, INPUT_PX, 3), np.uint8)
    for j, i in enumerate(rows):
        out[j] = to_uint8(preprocess(_SPLIT.image(int(i))))
    return out


def build_convnet(input_shape=(INPUT_PX, INPUT_PX, 3), dropout_rate=0.25, regulizer_parameter=1e-5, n_outputs=30):
    import keras
    from keras.layers import Activation, BatchNormalization, Conv2D, Dense, Input, RandomFlip, RandomRotation, Reshape
    from keras.regularizers import l1, l2

    class AlwaysDropout(keras.layers.Dropout):
        """Dropout that stays on at prediction time without switching later layers into training mode."""

        def call(self, inputs, training=None):
            return super().call(inputs, training=True)

    def penalties(reg):
        return dict(kernel_regularizer=reg, bias_regularizer=reg,
                    activity_regularizer=reg if ACTIVITY_PENALTY else None,
                    kernel_initializer="he_normal", bias_initializer="ones")

    def conv(x, filters, kernel, stride):
        return Conv2D(filters=filters, kernel_size=(kernel, kernel), strides=(stride, stride),
                      **penalties(l1(regulizer_parameter)))(x)

    main_input = Input(shape=input_shape, name="Main-Input")
    # the random part of the 2018 pipeline, on the GPU and active only while training:
    # flips on both axes, then a rotation of 0-45 degrees with reflected edges
    x = RandomFlip("horizontal_and_vertical", name="flips")(main_input)
    x = RandomRotation(factor=(0.0, 0.125), fill_mode="reflect", interpolation="bilinear", name="rotation")(x)

    x = BatchNormalization()(x)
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
    split = ctx.train_split()
    n = len(split)

    # start the cache builders before JAX starts (spawned processes, nothing forked)
    order = np.random.default_rng(0).permutation(n)
    chunks = [order[lo:lo + CHUNK] for lo in range(0, n, CHUNK)]
    cache = np.empty((n, INPUT_PX, INPUT_PX, 3), np.uint8)   # cache[p] holds image order[p]
    targets = np.asarray(split.targets, np.float32)[order]
    state = {"filled": 0, "done": False}
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))

    def fill():
        pos = 0
        try:
            for arr in pool.imap(_prep_chunk, chunks):
                cache[pos:pos + len(arr)] = arr
                pos += len(arr)
                state["filled"] = pos
        except Exception:
            pass
        state["done"] = True

    filler = threading.Thread(target=fill, daemon=True)
    filler.start()

    import keras

    keras.utils.set_random_seed(0)
    model = build_convnet()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss=masked_mse,
                  metrics=[keras.metrics.MeanMetricWrapper(masked_mse, name="mse")])

    rng = np.random.default_rng(1)
    seen = 0
    while ctx.time_left() > 10:
        filled = state["filled"]
        building = filled < n and not state["done"]
        if filled < MIN_CACHED and building:
            time.sleep(0.05)
            continue
        if building and seen > REUSE_CAP * filled:
            time.sleep(0.02)
            continue
        if filled == 0:
            break
        idx = rng.integers(0, filled, BATCH)
        x = cache[idx].astype(np.float32) * np.float32(1.0 / 255.0)
        y = targets[idx]
        model.reset_metrics()
        logs = model.train_on_batch(x, y, return_dict=True)  # loss = MSE + the penalties on weights
        ctx.step(len(x), float(logs["mse"]))
        seen += len(x)

    try:
        pool.terminate()
    except Exception:
        pass

    def predict(images):
        # the same cached form as in training (uint8 after equalisation), no flips or rotation
        x = np.stack([to_uint8(preprocess(im)) for im in images]).astype(np.float32) * np.float32(1.0 / 255.0)
        n_img = len(x)
        if n_img < BATCH:  # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((BATCH - n_img,) + x.shape[1:], np.float32)])
        tiled = np.tile(x, (PASSES_PER_CALL, 1, 1, 1))
        total = np.zeros((BATCH, 30), np.float64)
        for _ in range(PREDICT_PASSES // PASSES_PER_CALL):
            total += np.asarray(model.predict_on_batch(tiled)).reshape(PASSES_PER_CALL, BATCH, 30).sum(0)
        return np.clip(total / PREDICT_PASSES, 0.0, 1.0)[:n_img]

    return {"predict": predict, "model": model}
