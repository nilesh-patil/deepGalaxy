"""Rung: the best recipe (ConvNeXt-Base, 128 px, Dirichlet-multinomial) with layer-wise learning-rate decay.

All pretrained rungs so far fine-tune every layer at the same learning rate (2e-4 at batch 64, a
high rate for full fine-tuning). Current ConvNeXt and ViT fine-tuning recipes use layer-wise
learning-rate decay instead: the head and the last stage get the full rate, and each group of
layers closer to the input gets a factor less. The generic early features (edges, colour blobs,
textures) are kept largely intact, and the late layers adapt to galaxy morphology. In a short
budget this also lets the top move fast without wrecking the stem.

The one step from candidate 91903f991238:
* Depth groups follow the ConvNeXt fine-tuning code: stem 0, stage 1 -> 1, stage 2 -> 2, stage 3
  in groups of 3 blocks -> 3..11, stage 4 -> 12, head 13; a downsampling layer belongs to the stage
  it opens. The rate of group d is 0.85 ** (13 - d) times the schedule (stem x0.12, stage 3 from
  x0.26 to x0.64, last stage x0.85, head x1).
* This is done in a subclass of keras AdamW that multiplies the learning rate per variable in
  update_step. The time-based cosine, warm-up, weight decay and clipping are unchanged.
"""

import math
import multiprocessing
import os
import queue
import re
import shutil
import tempfile
import threading
import time

import numpy as np
from PIL import Image

IDEA = "engineering step: the ConvNeXt-Base 128 px Dirichlet-multinomial recipe fine-tuned with layer-wise learning-rate decay (0.85 per depth group, stem x0.12, head x1)"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications ConvNeXtBase weights='imagenet'"
INPUT_PX = 128
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add nothing)"

CACHE_PX = 144
CROP_PX = 128
CROP_FRAC = 320 / 424
BATCH = 64
TTA_VIEWS = 8
PEAK_LR = 2e-4
LAYER_DECAY = 0.85
TOP_DEPTH = 13
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 300
FINAL_LR_FRAC = 0.02
RESERVE_S = 35.0
FIRST_STEP_MIN_S = 150.0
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

    inp = keras.Input((CROP_PX, CROP_PX, 3))
    base = keras.applications.ConvNeXtBase(include_top=False, include_preprocessing=True, weights="imagenet",
                                           input_shape=(CROP_PX, CROP_PX, 3), pooling="avg")
    feats = layers.Dropout(0.1)(base(inp))
    head = layers.Dense(q.shape[0], dtype="float32",
                        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01))
    out = Concentration(dtype="float32")(head(feats))
    model = keras.Model(inp, out)
    p = np.clip(30.0 * np.asarray(answer_means, np.float64) / 99.0, 1e-4, 0.99)
    head.bias.assign(np.log(p / (1.0 - p)).astype("float32"))
    return model


def depth_group(name):
    """Depth group of a ConvNeXt-Base variable from the names of its layers (0 = stem, TOP_DEPTH = head)."""
    m = re.search(r"stage_(\d+)_block_(\d+)", name)
    if m:
        s, b = int(m.group(1)), int(m.group(2))
        if s == 0:
            return 1
        if s == 1:
            return 2
        if s == 2:
            return 3 + b // 3
        return 12
    m = re.search(r"downsampling_(?:block|layernorm|conv)_(\d+)", name)
    if m:
        return {0: 2, 1: 3, 2: 12}.get(int(m.group(1)), TOP_DEPTH)
    if "stem" in name:
        return 0
    return TOP_DEPTH


def layer_scales(model):
    """id(variable) -> learning-rate multiplier."""
    scales = {}

    def walk(layer, prefix):
        name = prefix + "/" + layer.name
        subs = getattr(layer, "layers", None)
        if subs:
            for sub in subs:
                walk(sub, name)
            return
        for v in layer.trainable_weights:
            key = name + "/" + str(getattr(v, "path", "") or getattr(v, "name", ""))
            scales[id(v)] = float(LAYER_DECAY ** (TOP_DEPTH - depth_group(key)))

    walk(model, "")
    for v in model.trainable_variables:
        if id(v) not in scales:
            key = str(getattr(v, "path", "") or getattr(v, "name", ""))
            scales[id(v)] = float(LAYER_DECAY ** (TOP_DEPTH - depth_group(key)))
    vals = np.array(list(scales.values()))
    print(f"layer-wise lr: {len(vals)} variables, {len(np.unique(np.round(vals, 6)))} groups, "
          f"min x{vals.min():.3f}, max x{vals.max():.3f}", flush=True)
    return scales


def make_optimizer(keras, scales):
    class LayerwiseAdamW(keras.optimizers.AdamW):
        """AdamW whose learning rate is multiplied per variable."""

        def update_step(self, gradient, variable, learning_rate):
            s = scales.get(id(variable), 1.0)
            if s != 1.0:
                learning_rate = learning_rate * s
            return super().update_step(gradient, variable, learning_rate)

    return LayerwiseAdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY, clipnorm=1.0)


def train(ctx):
    split = ctx.train_split()
    cache = ImageCache(split, CACHE_PX)
    q = question_matrix(ctx.questions)
    table = vote_counts(split, q)[cache.order]

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(keras, q, ctx.answer_means)
    opt = make_optimizer(keras, layer_scales(model))
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=opt, loss=make_dirichlet_multinomial_loss(q))

    qq = (q @ q.T).astype(np.float64)

    def predict(images):
        x = predict_input(images)
        alpha = np.asarray(model.predict_on_batch(dihedral_views(x)), np.float64)
        frac = alpha / (alpha @ qq)
        frac = frac.reshape(TTA_VIEWS, BATCH, -1).mean(0)
        return np.clip(frac[:len(images)], 0.0, 1.0).astype(np.float32)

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
