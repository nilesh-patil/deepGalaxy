"""Rung: a vision transformer, DeiT-Small distilled, pretrained on ImageNet (keras_hub preset).

It uses the same pipeline, loss and test-time averaging as the pretrained ConvNeXt-Tiny rung, so
the step is the family: a patch-16 transformer instead of a convnet.

Pipeline:
* Spawned loader processes decode each image once at reduced size (PIL draft, 424 -> 212 px).
  They keep the central 320/424 of the frame at 160 px in a uint8 memmap (13.2 GB, held in the
  page cache).
* Training takes a random 144 px crop plus one of the 8 symmetries of the square.
* The model resizes the 144 px crop to the 224 px the preset was trained at, on the GPU, and
  applies the ImageNet mean / std. So the network sees 224 px, with the detail of a 144 px crop.

Head and training:
* The head is the class token concatenated with the mean of all tokens, dropout 0.1, and
  Dense(30) in float32.
* A softmax within each question; masked MSE on the vote fractions of asked questions.
* AdamW 1e-4 (the value of arXiv:2512.23691), weight decay 0.05, 300 warm-up steps, then a cosine
  decay over the wall-clock time left. mixed_bfloat16, batch 64.
* Prediction is the mean over the 8 symmetries of the centre crop.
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

IDEA = "transformer: ImageNet-pretrained DeiT-Small (distilled) fine-tuned at 224 px, same cached pipeline / per-question softmax / masked MSE / 8-view TTA as the ConvNeXt rung"
CATEGORY = "architecture"
FAMILY = "transformer"
PRETRAINED = "imagenet: keras_hub deit_small_distilled_patch16_224_imagenet"
INPUT_PX = 224
LOSS = "mean squared error on the vote fractions of asked questions (unasked masked), softmax within each question"

PRESET = "deit_small_distilled_patch16_224_imagenet"
CACHE_PX = 160
CROP_PX = 144           # crop taken from the cache, resized to INPUT_PX on the GPU
CROP_FRAC = 320 / 424
BATCH = 64
TTA_VIEWS = 8
PEAK_LR = 1e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 300
FINAL_LR_FRAC = 0.02
RESERVE_S = 75.0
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
    from keras import ops

    y_true = ops.cast(y_true, "float32")
    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def build_model(keras, q, answer_means):
    import keras_hub
    from keras import layers, ops

    member = q.T.copy()
    mean = (np.array([0.485, 0.456, 0.406]) * 255.0).astype("float32")
    std = (np.array([0.229, 0.224, 0.225]) * 255.0).astype("float32")

    class ToBackbone(layers.Layer):
        """Resize to the preset's 224 px and apply the ImageNet mean / std."""

        def call(self, x):
            x = ops.image.resize(ops.cast(x, "float32"), (INPUT_PX, INPUT_PX), interpolation="bilinear")
            return (x - ops.convert_to_tensor(mean)) / ops.convert_to_tensor(std)

    class TokenPool(layers.Layer):
        def call(self, tokens):
            tokens = ops.cast(tokens, "float32")
            return ops.concatenate([tokens[:, 0, :], ops.mean(tokens, axis=1)], axis=-1)

    class GroupSoftmax(layers.Layer):
        def call(self, logits):
            logits = ops.cast(logits, "float32")
            m = ops.convert_to_tensor(member)
            masked = ops.where(ops.expand_dims(m, 0) > 0, ops.expand_dims(logits, 1), -1e9)
            gmax = ops.max(masked, axis=-1)
            e = ops.exp(logits - ops.matmul(gmax, m))
            denom = ops.matmul(ops.matmul(e, ops.transpose(m)), m)
            return e / denom

    try:
        backbone = keras_hub.models.DeiTBackbone.from_preset(PRESET, dtype="mixed_bfloat16")
    except TypeError:
        backbone = keras_hub.models.DeiTBackbone.from_preset(PRESET)

    inp = keras.Input((CROP_PX, CROP_PX, 3))
    tokens = backbone(ToBackbone(dtype="float32")(inp))
    feats = layers.Dropout(0.1)(TokenPool(dtype="float32")(tokens))
    head = layers.Dense(q.shape[0], dtype="float32",
                        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01))
    out = GroupSoftmax(dtype="float32")(head(feats))
    model = keras.Model(inp, out)
    means = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1.0)
    head.bias.assign(np.log(means).astype("float32"))
    return model


def train(ctx):
    split = ctx.train_split()
    cache = ImageCache(split, CACHE_PX)
    table = np.asarray(split.targets, np.float32)[cache.order]

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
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
