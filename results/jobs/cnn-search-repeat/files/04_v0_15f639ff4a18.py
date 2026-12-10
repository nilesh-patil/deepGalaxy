"""Rung: the loss step of the galaxy-morphology literature on top of a pretrained ConvNeXt-Tiny.

This file is the ConvNeXt-Tiny / 128 px recipe of its sibling rung with one change, the loss.
That recipe is: ImageNet weights, a cached uint8 pipeline, a random crop plus the 8 symmetries
of the square, 8-view test-time averaging, and AdamW with a time-based cosine schedule. The sibling
regresses vote fractions with a masked MSE. Here the network predicts Dirichlet concentrations,
alpha = 1 + 99 * sigmoid(logit), one per answer. Per question the loss is the negative
log-likelihood of the vote COUNTS k (N = sum k) under a Dirichlet-multinomial:
    log p = lgamma(A) - lgamma(N + A) + sum_i [lgamma(k_i + alpha_i) - lgamma(alpha_i)] + const
with A = sum alpha. This is summed over questions and averaged over the batch.
* An unasked question has N = 0 and adds exactly nothing.
* Questions with few votes weigh less, because their fractions are noisy.
* Counts are round(fraction * votes of the question).
The predicted fraction is alpha_i / A, averaged over the 8 views.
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

IDEA = "loss step: pretrained ConvNeXt-Tiny 128 px recipe, but trained with the Dirichlet-multinomial likelihood of vote counts instead of MSE on fractions"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtTiny weights='imagenet' (ImageNet-1k)"
INPUT_PX = 128
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add nothing)"

CACHE_PX = 144
CROP_PX = 128
CROP_FRAC = 320 / 424
BATCH = 64
TTA_VIEWS = 8
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 300
FINAL_LR_FRAC = 0.02
RESERVE_S = 60.0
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


def vote_counts(split, q):
    """(N, 30) vote counts per answer; 0 where the question was not asked."""
    qidx = np.argmax(q, axis=1)
    frac = np.nan_to_num(np.asarray(split.targets, np.float64), nan=0.0)
    votes = np.asarray(split.votes, np.float64)[:, qidx]
    return np.rint(frac * votes).astype(np.float32)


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


def make_dirichlet_multinomial_loss(q):
    import jax.numpy as jnp
    from jax.scipy.special import gammaln

    qj = jnp.asarray(q)

    def dirichlet_multinomial_nll(y_true, y_pred):
        k = jnp.asarray(y_true, jnp.float32)
        alpha = jnp.asarray(y_pred, jnp.float32)
        a_sum = alpha @ qj                       # (n, n_questions)
        n_sum = k @ qj
        ll = jnp.sum(gammaln(a_sum) - gammaln(n_sum + a_sum), axis=-1) \
            + jnp.sum(gammaln(k + alpha) - gammaln(alpha), axis=-1)
        return -jnp.mean(ll)

    return dirichlet_multinomial_nll


def build_model(keras, q, answer_means):
    from keras import layers, ops

    class Concentration(layers.Layer):
        def call(self, logits):
            return 1.0 + 99.0 * ops.sigmoid(ops.cast(logits, "float32"))

    inp = keras.Input((CROP_PX, CROP_PX, 3))
    base = keras.applications.ConvNeXtTiny(include_top=False, include_preprocessing=True, weights="imagenet",
                                           input_shape=(CROP_PX, CROP_PX, 3), pooling="avg")
    feats = layers.Dropout(0.1)(base(inp))
    head = layers.Dense(q.shape[0], dtype="float32",
                        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01))
    out = Concentration(dtype="float32")(head(feats))
    model = keras.Model(inp, out)
    # start at alpha_i = 1 + 30 * mean fraction, i.e. close to the mean answer
    p = np.clip(30.0 * np.asarray(answer_means, np.float64) / 99.0, 1e-4, 0.99)
    head.bias.assign(np.log(p / (1.0 - p)).astype("float32"))
    return model


def train(ctx):
    split = ctx.train_split()
    cache = ImageCache(split, CACHE_PX)
    q = question_matrix(ctx.questions)
    table = vote_counts(split, q)[cache.order]

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(keras, q, ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY, clipnorm=1.0)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=opt, loss=make_dirichlet_multinomial_loss(q))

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

    qq = (q @ q.T).astype(np.float64)  # (30, 30): sums alpha over each answer's question

    def predict(images):
        x = predict_input(images)
        alpha = np.asarray(model.predict_on_batch(dihedral_views(x)), np.float64)
        frac = alpha / (alpha @ qq)
        frac = frac.reshape(TTA_VIEWS, BATCH, -1).mean(0)
        return np.clip(frac[:len(images)], 0.0, 1.0).astype(np.float32)

    predict([Image.new("RGB", (424, 424))])  # compile the prediction step inside the budget
    return {"predict": predict, "model": model}
