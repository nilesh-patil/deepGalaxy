"""Rung: an ImageNet-pretrained modern convnet, ConvNeXt-Tiny, fine-tuned at 128 px.

The step from the 2018 rungs is the backbone: keras.applications ConvNeXtTiny with its ImageNet-1k
weights instead of a small network trained from scratch. Making that step work inside 20 minutes
needs a matching input pipeline, so the file also replaces the 2018 one.

Input pipeline (CPU side, built once and used for every epoch):
* 7 spawned loader processes decode every training image once. They decode at reduced size with
  PIL's draft mode (424 -> 212 px), take the central 320/424 of the frame and resize it to 144 px.
  The uint8 result goes into a numpy memmap on disk that the page cache keeps in RAM (10.7 GB).
* The cache is filled in a random order. Training starts as soon as the model is compiled and
  samples from the part of the cache that is already filled.
* Two threads cut batches from the cache: a random 128 px crop, a random 90 degree turn and a random
  flip (the 8 symmetries of the square). There is no histogram equalisation; the network gets raw
  0..255 RGB, which is what the pretrained weights expect.

Model and training:
* ConvNeXtTiny(include_top=False, pooling="avg"), dropout 0.1, Dense(30) in float32.
* A softmax inside each question, so every question's answers sum to one as the targets do.
  The output bias starts at log(mean vote fraction).
* Masked mean squared error over the asked questions, which is the metric squared.
* AdamW 2e-4, weight decay 0.05 (not on biases and norms), clipnorm 1, 300 warm-up steps, then a
  cosine decay over the wall-clock time that is left. mixed_float16, batch 64.
* Prediction: centre 128 px crop, the mean over the 8 symmetries of the square. The prediction
  step is compiled inside the budget.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
import time

import numpy as np
from PIL import Image

IDEA = "ImageNet-pretrained ConvNeXt-Tiny fine-tuned at 128 px (cached uint8 pipeline, dihedral augmentation + 8-view TTA, per-question softmax, masked MSE, AdamW cosine)"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny weights='imagenet' (ImageNet-1k)"
INPUT_PX = 128
LOSS = "mean squared error on the vote fractions of asked questions (unasked masked), softmax within each question"

CACHE_PX = 144          # side of the cached image
CROP_PX = 128           # random crop at training, centre crop at prediction
CROP_FRAC = 320 / 424   # central part of the frame that is cached
BATCH = 64
TTA_VIEWS = 8
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 300
FINAL_LR_FRAC = 0.02
RESERVE_S = 60.0        # seconds kept for cleanup and compiling the prediction step
WORKERS = 7
CHUNK = 256
PRODUCERS = 2


def decode(img, size):
    """Reduced-size jpeg decode, central CROP_FRAC of the frame, resized to size x size uint8."""
    try:
        img.draft("RGB", (212, 212))
    except Exception:
        pass
    img = img.convert("RGB")
    w, h = img.size
    cw, ch = w * CROP_FRAC, h * CROP_FRAC
    box = ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)
    return np.asarray(img.resize((size, size), Image.Resampling.BILINEAR, box=box), dtype=np.uint8)


# --- loader processes: each decodes a span of the shuffled order into the shared memmap ---
_W = {}


def _init_worker(split, path, shape, order):
    _W["split"] = split
    _W["cache"] = np.memmap(path, dtype=np.uint8, mode="r+", shape=shape)
    _W["order"] = order


def _fill(span):
    lo, hi = span
    split, cache, order = _W["split"], _W["cache"], _W["order"]
    size = cache.shape[1]
    for p in range(lo, hi):
        cache[p] = decode(split.image(int(order[p])), size)
    return hi


def _cache_dir(nbytes):
    for d in ("/var/tmp", os.getcwd(), tempfile.gettempdir()):
        try:
            if os.access(d, os.W_OK) and shutil.disk_usage(d).free > nbytes + (2 << 30):
                return tempfile.mkdtemp(prefix="imgcache_", dir=d)
        except OSError:
            pass
    raise RuntimeError("no disk room for the image cache")


class ImageCache:
    """uint8 images in shuffled order; positions [0, ready) are filled."""

    def __init__(self, split, size, seed=0):
        n = len(split)
        self.order = np.random.default_rng(seed).permutation(n)
        self.shape = (n, size, size, 3)
        self.dir = _cache_dir(int(np.prod(self.shape)))
        path = os.path.join(self.dir, "images.u8")
        self.images = np.memmap(path, dtype=np.uint8, mode="w+", shape=self.shape)
        self.ready = 0
        self.pool = multiprocessing.get_context("spawn").Pool(
            WORKERS, initializer=_init_worker, initargs=(split, path, self.shape, self.order))
        spans = [(lo, min(n, lo + CHUNK)) for lo in range(0, n, CHUNK)]
        threading.Thread(target=self._follow, args=(spans,), daemon=True).start()

    def _follow(self, spans):
        try:
            for hi in self.pool.imap(_fill, spans):
                self.ready = hi
        except Exception:
            pass

    def close(self):
        try:
            self.pool.terminate()
        except Exception:
            pass
        self.images = None
        shutil.rmtree(self.dir, ignore_errors=True)


def _produce(cache, table, out_q, stop, seed):
    """Random crop + one of the 8 symmetries of the square, float32 batches."""
    rng = np.random.default_rng(seed)
    room = CACHE_PX - CROP_PX
    while not stop.is_set():
        ready = cache.ready
        if ready < 4 * BATCH:
            time.sleep(0.05)
            continue
        pos = np.sort(rng.integers(0, ready, BATCH))
        raw = cache.images[pos]
        x = np.empty((BATCH, CROP_PX, CROP_PX, 3), np.float32)
        shifts = rng.integers(0, room + 1, (BATCH, 2))
        turns = rng.integers(0, 4, BATCH)
        flips = rng.integers(0, 2, BATCH)
        for j in range(BATCH):
            im = raw[j, shifts[j, 0]:shifts[j, 0] + CROP_PX, shifts[j, 1]:shifts[j, 1] + CROP_PX]
            im = np.rot90(im, int(turns[j]))
            if flips[j]:
                im = im[:, ::-1]
            x[j] = im
        item = (x, table[pos])
        while not stop.is_set():
            try:
                out_q.put(item, timeout=0.2)
                break
            except queue.Full:
                continue


def question_matrix(questions):
    """(30, n_questions) 0/1 matrix: answer i belongs to question j."""
    sizes = [len(a) for a in questions.values()]
    q = np.zeros((sum(sizes), len(sizes)), np.float32)
    i = 0
    for j, s in enumerate(sizes):
        q[i:i + s, j] = 1.0
        i += s
    return q


def dihedral_views(x):
    out = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        out.append(r)
        out.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(out), dtype=np.float32)


def predict_input(images):
    off = (CACHE_PX - CROP_PX) // 2
    x = np.zeros((BATCH, CROP_PX, CROP_PX, 3), np.uint8)
    for j, im in enumerate(images):
        x[j] = decode(im, CACHE_PX)[off:off + CROP_PX, off:off + CROP_PX]
    return x


def lr_at(step, frac):
    warm = min(1.0, (step + 1) / WARMUP_STEPS)
    cos = FINAL_LR_FRAC + (1.0 - FINAL_LR_FRAC) * 0.5 * (1.0 + np.cos(np.pi * min(1.0, max(0.0, frac))))
    return float(PEAK_LR * warm * cos)


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    from keras import ops

    y_true = ops.cast(y_true, "float32")
    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def build_model(keras, q, answer_means):
    from keras import layers, ops

    member = q.T.copy()  # (n_questions, 30)

    class GroupSoftmax(layers.Layer):
        """Softmax over the answers of each question."""

        def call(self, logits):
            logits = ops.cast(logits, "float32")
            m = ops.convert_to_tensor(member)
            masked = ops.where(ops.expand_dims(m, 0) > 0, ops.expand_dims(logits, 1), -1e9)
            gmax = ops.max(masked, axis=-1)                       # (n, n_questions)
            e = ops.exp(logits - ops.matmul(gmax, m))
            denom = ops.matmul(ops.matmul(e, ops.transpose(m)), m)
            return e / denom

    inp = keras.Input((CROP_PX, CROP_PX, 3))
    base = keras.applications.ConvNeXtTiny(include_top=False, include_preprocessing=True, weights="imagenet",
                                           input_shape=(CROP_PX, CROP_PX, 3), pooling="avg")
    feats = layers.Dropout(0.1)(base(inp))
    head = layers.Dense(q.shape[0], dtype="float32",
                        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01))
    out = GroupSoftmax(dtype="float32")(head(feats))
    model = keras.Model(inp, out)
    means = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1.0)
    head.bias.assign(np.log(means).astype("float32"))
    return model


def train(ctx):
    split = ctx.train_split()
    cache = ImageCache(split, CACHE_PX)          # loader processes start before JAX
    table = np.asarray(split.targets, np.float32)[cache.order]

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")
    q = question_matrix(ctx.questions)
    model = build_model(keras, q, ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY, clipnorm=1.0)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=opt, loss=masked_mse)

    stop = threading.Event()
    batches = queue.Queue(maxsize=8)
    for i in range(PRODUCERS):
        threading.Thread(target=_produce, args=(cache, table, batches, stop, 100 + i), daemon=True).start()

    t_begin = ctx.time_left()
    span = max(1.0, t_begin - RESERVE_S)
    step = 0
    try:
        while ctx.time_left() > RESERVE_S:
            try:
                x, y = batches.get(timeout=1.0)
            except queue.Empty:
                continue
            opt.learning_rate = lr_at(step, (t_begin - ctx.time_left()) / span)
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))
            step += 1
    finally:
        stop.set()
        cache.close()

    def predict(images):
        x = predict_input(images)
        out = np.asarray(model.predict_on_batch(dihedral_views(x)), np.float64)
        out = out.reshape(TTA_VIEWS, BATCH, -1).mean(0)
        return np.clip(out[:len(images)], 0.0, 1.0).astype(np.float32)

    predict([Image.new("RGB", (424, 424))])  # compile the prediction step inside the budget
    return {"predict": predict, "model": model}
