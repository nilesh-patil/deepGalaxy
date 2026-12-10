"""Rung: progressive resolution on the best recipe (ConvNeXt-Base, zoomed 240/424, Dirichlet-multinomial).

The 176 px ConvNeXt-Tiny rung beat its 128 px twin (0.1748 against 0.1752) while seeing only 56% as
many images. More pixels on the galaxy help, but they cost GPU time. This rung moves through the
budget in two phases.
* Phase 1, the first 70% of the time: the network sees 128 px, exactly the field of view of the
  best rung. A random 176 px crop of the 198 px cache is shrunk to 128 px. This runs at the speed of
  the best rung, about 520 images/s.
* Phase 2, the rest: the same crops at their full 176 px. The network adapts to the larger apparent
  size of the galaxy and to the extra detail (bars, arms, bulges are the worst questions). It then
  predicts at 176 px. Training at low resolution and finishing at the test resolution is the
  FixRes / progressive-resizing recipe.
The backbone is built with a free spatial size, so the switch only costs one more JIT compile of
the training step.

The one step from candidate 4a994b62572d: the input resolution schedule (128 px throughout -> 128 px,
then 176 px for the last 30%, prediction at 176 px). Same field of view, loss, optimiser, LR
schedule, augmentation and TTA.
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

IDEA = "engineering step: progressive resolution, the zoomed ConvNeXt-Base Dirichlet-multinomial recipe trained at 128 px for the first 70% of the time, then fine-tuned and predicted at 176 px (same field of view)"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtBase weights='imagenet'"
INPUT_PX = 176
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add nothing)"

CACHE_PX = 198
FULL_PX = 176
LOW_PX = 128
CROP_FRAC = 240 / 424
SWITCH_FRAC = 0.70
SWITCH_MIN_LEFT = 180.0
BATCH = 64
TTA_VIEWS = 8
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 300
FINAL_LR_FRAC = 0.02
RESERVE_S = 35.0
FIRST_STEP_MIN_S = 150.0
WORKERS = 7
CHUNK = 256
PRODUCERS = 3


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


def shrink(im, px):
    if im.shape[0] == px:
        return im
    return np.asarray(Image.fromarray(np.ascontiguousarray(im)).resize((px, px), Image.Resampling.BILINEAR),
                      dtype=np.uint8)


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


def _produce(cache, table, out_q, stop, seed, phase):
    rng = np.random.default_rng(seed)
    room = CACHE_PX - FULL_PX
    try:
        while not stop.is_set():
            ready = cache.ready
            if ready < 4 * BATCH:
                time.sleep(0.05)
                continue
            px = phase["px"]
            pos = np.sort(rng.integers(0, ready, BATCH))
            raw = cache.images[pos]
            xb = np.empty((BATCH, px, px, 3), np.uint8)
            shifts = rng.integers(0, room + 1, (BATCH, 2))
            turns = rng.integers(0, 4, BATCH)
            flips = rng.integers(0, 2, BATCH)
            for j in range(BATCH):
                im = raw[j, shifts[j, 0]:shifts[j, 0] + FULL_PX, shifts[j, 1]:shifts[j, 1] + FULL_PX]
                im = shrink(im, px)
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


def predict_input(images, px):
    off = (CACHE_PX - FULL_PX) // 2
    x = np.zeros((BATCH, px, px, 3), np.uint8)
    for j, im in enumerate(images):
        x[j] = shrink(decode(im, CACHE_PX)[off:off + FULL_PX, off:off + FULL_PX], px)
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
        a_sum = alpha @ qj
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

    inp = keras.Input((None, None, 3))
    base = keras.applications.ConvNeXtBase(include_top=False, include_preprocessing=True, weights="imagenet",
                                           input_shape=(None, None, 3), pooling="avg")
    feats = layers.Dropout(0.1)(base(inp))
    head = layers.Dense(q.shape[0], dtype="float32",
                        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01))
    out = Concentration(dtype="float32")(head(feats))
    model = keras.Model(inp, out)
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

    qq = (q @ q.T).astype(np.float64)
    state = {"px": LOW_PX}   # the largest input size trained so far; prediction uses it

    def predict(images):
        x = predict_input(images, state["px"])
        alpha = np.asarray(model.predict_on_batch(dihedral_views(x)), np.float64)
        frac = alpha / (alpha @ qq)
        frac = frac.reshape(TTA_VIEWS, BATCH, -1).mean(0)
        return np.clip(frac[:len(images)], 0.0, 1.0).astype(np.float32)

    blank = [Image.new("RGB", (424, 424))]
    phase = {"px": LOW_PX}
    stop = threading.Event()
    batches = queue.Queue(maxsize=8)
    for i in range(PRODUCERS):
        threading.Thread(target=_produce, args=(cache, table, batches, stop, 100 + i, phase),
                         daemon=True).start()

    t_begin = ctx.time_left()
    span = max(1.0, t_begin - RESERVE_S)
    step = 0
    try:
        while ctx.time_left() > RESERVE_S:
            if step == 0 and ctx.time_left() < FIRST_STEP_MIN_S:
                break
            frac = (t_begin - ctx.time_left()) / span
            if (phase["px"] == LOW_PX and step > 0 and frac >= SWITCH_FRAC
                    and ctx.time_left() > SWITCH_MIN_LEFT):
                phase["px"] = FULL_PX
            try:
                x, y = batches.get(timeout=1.0)
            except queue.Empty:
                continue
            opt.learning_rate = lr_at(step, frac)
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))
            step += 1
            if x.shape[1] > state["px"]:
                state["px"] = int(x.shape[1])
                predict(blank)   # compile the prediction step at the final size inside the budget
    finally:
        stop.set()
        cache.close()

    predict(blank)
    return {"predict": predict, "model": model}
