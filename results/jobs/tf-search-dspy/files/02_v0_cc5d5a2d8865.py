"""Rung 1 of the formulation search: the same sequence and the same network as rung 0, with the answer
posed as one softmax per question.

Everything up to the last layer is rung 0 (``patch_sigmoid.py``): the central 256 px of the image at half
resolution, an 8 x 8 grid of 16 px patches, a linear patch embedding, learned positions, 6 pre-norm encoder
blocks of width 192, the mean over the 64 output tokens; AdamW (weight decay 0.05), batch 128, warm-up to
5e-4 over the first 5% of the time budget and a cosine to zero, float32, no augmentation.

What changes is how the answer is posed. The labels are a decision tree: 10 questions, each with its own
2 to 6 answers, and the vote fractions of one question sum to one. So the last layer gives 30 numbers that
are read as 10 groups, one group per question, and a softmax is taken inside every group. Training target:
per question the cross-entropy between the volunteers' vote fractions and that softmax, summed over the
questions that were asked for the galaxy and divided by the number of asked questions in the batch. A
question that was not asked adds nothing to the loss.

The answer: per question the softmax probabilities are its vote fractions, so they sum to one inside every
question by construction.
"""

import multiprocessing
import os
from collections import deque

import numpy as np

IDEA = "rung 1: rung 0 with the answer posed as one softmax per question (10 groups over the 30 outputs), soft-label cross-entropy on asked questions"
CATEGORY = "target"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 128
LOSS = "per question cross-entropy between the vote fractions and a softmax over its answers, mean over asked questions"
FORMULATION_INPUT = "central 256 px of the image at half resolution (128 px, RGB, pixel/255) cut into an 8x8 grid of 16 px patches; each flattened patch is one token, learned positions"
FORMULATION_OUTPUT = "30 outputs read from the mean of the 64 output tokens as 10 groups, one softmax per question; cross-entropy against the vote fractions of asked questions"
OUTPUT_RULE = "per question the softmax over its answers gives its vote fractions (they sum to one inside each question)"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

VIEW = 128             # side of the centre view the network sees, in half-resolution pixels
PATCH = 16
GRID = VIEW // PATCH   # 8 patches a side
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05          # share of the time budget spent on the linear warm-up
PREDICT_BATCH = 64
WORKERS = 7            # loader processes


def view(img):
    """The centre view of one 424 px image as a (128, 128, 3) uint8 array."""
    half = np.asarray(img.reduce(2))    # 2x2 block average: 212 px
    lo = (half.shape[0] - VIEW) // 2
    return half[lo:lo + VIEW, lo:lo + VIEW, :3]


# --- loader processes: each holds the training split and turns a list of row numbers into a batch ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_batch(rows):
    return np.stack([view(_SPLIT.image(int(i))) for i in rows]), _SPLIT.targets[rows]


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


def build_encoder(n_outputs, output_activation):
    import keras
    from keras import layers

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    image = keras.Input((VIEW, VIEW, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = layers.Conv2D(WIDTH, PATCH, strides=PATCH, name="patch_projection")(x)   # a linear map of every 16x16x3 patch
    x = layers.Reshape((GRID * GRID, WIDTH))(x)
    x = AddPositions(name="positions")(x)
    for _ in range(DEPTH):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.MultiHeadAttention(num_heads=HEADS, key_dim=WIDTH // HEADS)(h, h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dense(MLP_UNITS, activation="gelu")(h)
        h = layers.Dense(WIDTH)(h)
        x = layers.Add()([x, h])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)   # the mean over the 64 output tokens
    out = layers.Dense(n_outputs, activation=output_activation, name="answers")(x)
    return keras.Model(image, out, name="patch_encoder")


def question_groups(questions):
    """(first, one past last) output index of every question, in the order of the 30 outputs."""
    groups, lo = [], 0
    for answers in questions.values():
        groups.append((lo, lo + len(answers)))
        lo += len(answers)
    return groups


def per_question_cross_entropy(groups):
    def loss(y_true, logits):
        from keras import ops

        total, asked_count = 0.0, 0.0
        for lo, hi in groups:
            target = y_true[:, lo:hi]
            asked = ops.isfinite(target[:, 0])           # an unasked question has no target at all
            target = ops.where(ops.isfinite(target), target, 0.0)
            entropy = -ops.sum(target * ops.log_softmax(logits[:, lo:hi], axis=-1), axis=-1)
            total = total + ops.sum(ops.where(asked, entropy, 0.0))
            asked_count = asked_count + ops.sum(ops.cast(asked, "float32"))
        return total / ops.maximum(asked_count, 1.0)

    return loss


def softmax_per_question(logits, groups):
    out = np.zeros_like(logits, dtype=np.float64)
    for lo, hi in groups:
        z = logits[:, lo:hi].astype(np.float64)
        z = np.exp(z - z.max(axis=1, keepdims=True))
        out[:, lo:hi] = z / z.sum(axis=1, keepdims=True)
    return out


def rate(done):
    """Learning rate after the share ``done`` of the time budget: linear warm-up, then a cosine to zero."""
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    feed = batches(pool, len(split))
    groups = question_groups(ctx.questions)
    model = build_encoder(30, None)   # 30 logits; the softmax per question is in the loss and in predict()
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                  loss=per_question_cross_entropy(groups))
    stop_before = 15 if ctx.train_seconds >= 300 else 5   # seconds kept back so that train() returns in time
    while ctx.time_left() > stop_before:
        x, y = next(feed)
        model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
        model.reset_metrics()
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        ctx.step(len(x), float(logs["loss"]))
    pool.terminate()

    def predict(images):
        x = np.stack([view(im) for im in images]).astype(np.float32)
        n = len(x)
        if n < PREDICT_BATCH:   # one fixed shape, so the prediction step is compiled once
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.float32)])
        return softmax_per_question(np.asarray(model.predict_on_batch(x))[:n], groups)

    return {"predict": predict, "model": model}
