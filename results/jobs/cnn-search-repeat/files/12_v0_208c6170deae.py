"""Rung: the loss of arXiv:2512.23691, a multinomial likelihood of the vote counts, on ConvNeXt-Small.

The best rung uses the Dirichlet-multinomial of arXiv:2102.08414. The 2025 baselines instead
predict, per question, the probability of each answer (a softmax within the question). They
train on the multinomial negative log-likelihood of the vote counts, summed over questions:
    -sum_q sum_i k_qi * log p_qi      (constant terms dropped)
An unasked question has k = 0 and adds nothing. Questions with more votes weigh more, and there
is no extra dispersion parameter. The prediction is p itself, averaged over the 8 dihedral views.

The step from the ConvNeXt-Small rung is the loss and its output layer (30 logits with a
per-question log-softmax, biases started at the log of the mean vote fractions). The backbone,
pipeline, optimiser, schedule and test-time averaging are unchanged.
"""

import math
import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
import time

import numpy as np
from PIL import Image

IDEA = "loss step: ConvNeXt-Small 128 px recipe trained with the multinomial likelihood of vote counts (per-question softmax, arXiv:2512.23691) instead of the Dirichlet-multinomial"
CATEGORY = "loss"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtSmall weights='imagenet'"
INPUT_PX = 128
LOSS = "multinomial negative log-likelihood of the vote counts with a softmax per question, summed over questions (unasked questions add nothing)"

CACHE_PX = 144
CROP_PX = 128
CROP_FRAC = 320 / 424
BATCH = 64
TTA_VIEWS = 8
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 300
FINAL_LR_FRAC = 0.02
RESERVE_S = 30.0
FIRST_STEP_MIN_S = 140.0
WORKERS = 7
CHUNK = 256
PRODUCERS = 2


def decode(img, size):
    """Jpeg decode at the smallest scale that still covers the crop, central CROP_FRAC, resized to size."""
    need = int(math.ceil(size / CROP_FRAC))
    try:
        img.draft("RGB", (need, need))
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
    try:
        while not stop.is_set():
            ready = cache.ready
            if ready < 4 * BATCH:
                time.sleep(0.05)
                continue
            pos = np.sort(rng.integers(0, ready, BATCH))
            raw = cache.images[pos]
            xb = np.empty((BATCH, CROP_PX, CROP_PX, 3), np.uint8)
            shifts = rng.integers(0, room + 1, (BATCH, 2))
            turns = rng.integers(0, 4, BATCH)
            flips = rng.integers(0, 2, BATCH)
            for j in range(BATCH):
                im = raw[j, shifts[j, 0]:shifts[j, 0] + CROP_PX, shifts[j, 1]:shifts[j, 1] + CROP_PX]
                im = np.rot90(im, int(turns[j]))
                if flips[j]:
                    im = im[:, ::-1]
                xb[j] = im
            item = (xb.astype(np.float32), table[pos])
            while not stop.is_set():
                try:
                    out_q.put(item, timeout=0.2)
                    break
                except queue.Full:
                    continue
    except Exception:
        if not stop.is_set():
            raise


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


def make_multinomial_loss(q):
    import jax
    import jax.numpy as jnp

    qj = jnp.asarray(q)             # (30, 10) answer -> question
    member = jnp.asarray(q.T > 0)   # (10, 30)

    def multinomial_nll(y_true, y_pred):
        k = jnp.asarray(y_true, jnp.float32)
        z = jnp.asarray(y_pred, jnp.float32)
        gmax = jnp.max(jnp.where(member[None], z[:, None, :], -1e30), axis=-1)   # (B, 10)
        gmax = jax.lax.stop_gradient(gmax)
        lse = jnp.log(jnp.exp(z - gmax @ qj.T) @ qj) + gmax                       # (B, 10)
        logp = z - lse @ qj.T                                                      # (B, 30)
        return -jnp.mean(jnp.sum(k * logp, axis=-1))

    return multinomial_nll


def group_softmax(z, q):
    """Per-question softmax of logits z (n, 30), in numpy."""
    member = q.T > 0
    gmax = np.max(np.where(member[None], z[:, None, :], -np.inf), axis=-1)
    e = np.exp(z - gmax @ q.T)
    return e / ((e @ q) @ q.T)


def build_model(keras, q, answer_means):
    from keras import layers

    inp = keras.Input((CROP_PX, CROP_PX, 3))
    base = keras.applications.ConvNeXtSmall(include_top=False, include_preprocessing=True, weights="imagenet",
                                            input_shape=(CROP_PX, CROP_PX, 3), pooling="avg")
    feats = layers.Dropout(0.1)(base(inp))
    head = layers.Dense(q.shape[0], dtype="float32",
                        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01))
    out = head(feats)
    model = keras.Model(inp, out)
    means = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1.0)
    head.bias.assign(np.log(means).astype("float32"))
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
    model.compile(optimizer=opt, loss=make_multinomial_loss(q))

    q64 = q.astype(np.float64)

    def predict(images):
        x = predict_input(images)
        z = np.asarray(model.predict_on_batch(dihedral_views(x)), np.float64)
        p = group_softmax(z, q64)
        p = p.reshape(TTA_VIEWS, BATCH, -1).mean(0)
        return np.clip(p[:len(images)], 0.0, 1.0).astype(np.float32)

    blank = [Image.new("RGB", (424, 424))]
    stop = threading.Event()
    batches = queue.Queue(maxsize=8)
    for i in range(PRODUCERS):
        threading.Thread(target=_produce, args=(cache, table, batches, stop, 100 + i), daemon=True).start()

    t_begin = ctx.time_left()
    span = max(1.0, t_begin - RESERVE_S)
    step = 0
    warmed = False
    try:
        while ctx.time_left() > RESERVE_S:
            if step == 0 and ctx.time_left() < FIRST_STEP_MIN_S:
                break
            try:
                x, y = batches.get(timeout=1.0)
            except queue.Empty:
                continue
            opt.learning_rate = lr_at(step, (t_begin - ctx.time_left()) / span)
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))
            step += 1
            if not warmed:
                predict(blank)
                warmed = True
    finally:
        stop.set()
        cache.close()

    predict(blank)
    return {"predict": predict, "model": model}
