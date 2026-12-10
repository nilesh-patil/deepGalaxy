"""Rung: the best rung (757b135acb2a) with a decode-once crop cache and the augmentation on the GPU.

The best rung is limited by its 7 loader processes. ResNet50 and ConvNeXtTiny both run at about
770 images/s at 160 px, while ConvNeXtSmall, with twice the compute, still reaches 525/s. For
every image of every epoch, each loader decodes the full 424 px jpeg, rotates a patch and
resizes it. One named step, the input pipeline:
  * Every jpeg is decoded once. The loaders cut the central 65 % of the frame and resize it to
    208 px, so its central 160 px are exactly the 50 % crop at 160 px that the best rung uses.
    The crops are written into a uint8 numpy memmap on local disk (about 22 GB, page-cached).
  * The random rotation (0-360 degrees), flip, +-6 % zoom and +-2 % shift are one affine
    resampling per image inside the model, on the GPU, followed by the central 160 px crop.
    This happens only in training; at prediction the model takes the central 160 px.
  * Training batches are fresh crops as they arrive from the loaders. Whenever none is waiting,
    a batch is drawn from the crops already in the cache, so the GPU never waits. Once the
    whole split is cached, the run continues epoch by epoch from the cache at the GPU's speed.
Unchanged: backbone, head, masked MSE, AdamW with the wall-clock cosine schedule, the EMA of the
weights and the 8-view dihedral test-time average. Building the cache (one pass over the split)
takes about the first quarter of a 1200 s run, and a small part of a 7200 s run. If no non-tmpfs
directory has room, the run falls back to decoding every epoch (still with the GPU augmentation).
"""

import math
import multiprocessing
import os
import queue
import shutil
import threading
import time
import uuid
from collections import deque

import numpy as np

IDEA = "decode every jpeg once into a uint8 crop cache (disk memmap) and do rotation/flip/zoom/shift augmentation on the GPU inside the model, so training is no longer limited by the CPU loaders; best ConvNeXtTiny 160 px EMA rung otherwise unchanged"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"

BATCH = 64
PEAK_LR = 1.5e-4
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.50                                  # the part of the frame the network sees
CACHE_PX = 208                                    # side of a cached crop
CACHE_FRAC = CROP_FRAC * CACHE_PX / INPUT_PX      # 0.65 of the frame is cached
SHIFT_FRAC = 0.02
SCALE_JITTER = 0.06
WORKERS = 7
AHEAD = 32
FRESH_QUEUE = 32
CACHE_QUEUE = 6
MIN_CACHED = 16384
STOP_MARGIN = 60
EMA_START = 0.5
EMA_WINDOW = 0.10
EMA_EVERY = 4


def crop_image(img):
    """PIL image -> (CACHE_PX, CACHE_PX, 3) uint8: the central CACHE_FRAC of the frame."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    half = CACHE_FRAC * min(w, h) / 2.0
    cx, cy = w / 2.0, h / 2.0
    out = img.resize((CACHE_PX, CACHE_PX), resample=Image.BILINEAR,
                     box=(cx - half, cy - half, cx + half, cy + half))
    return np.ascontiguousarray(np.asarray(out, dtype=np.uint8))


_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_crops(rows):
    return np.stack([crop_image(_SPLIT.image(int(i))) for i in rows])


def _mount_type(path):
    try:
        real = os.path.realpath(path)
        best, fstype = "", ""
        with open("/proc/mounts") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mnt = parts[1]
                if (real == mnt or real.startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best):
                    best, fstype = mnt, parts[2]
        return fstype
    except Exception:
        return ""


def open_cache(n):
    shape = (n, CACHE_PX, CACHE_PX, 3)
    nbytes = int(np.prod(shape))
    for d in ("/var/tmp", os.path.expanduser("~"), os.getcwd()):
        try:
            if not (os.path.isdir(d) and os.access(d, os.W_OK)):
                continue
            if _mount_type(d) in ("tmpfs", "ramfs"):
                continue
            if shutil.disk_usage(d).free < nbytes + (8 << 30):
                continue
            path = os.path.join(d, "crop_cache_%d_%s.npy" % (os.getpid(), uuid.uuid4().hex[:8]))
            arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=shape)
            return arr, path
        except Exception:
            continue
    return None, None


def masked_mse(y_true, y_pred):
    from keras import ops

    y_pred = ops.cast(y_pred, "float32")
    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def build_model(answer_means):
    import keras
    from keras import ops

    class GpuAugment(keras.layers.Layer):
        """uint8 crop -> float32; in training one random affine resampling (rotation, flip, zoom,
        shift) about the centre; always the central out_px square at the end."""

        def __init__(self, out_px, shift_px, scale_jitter, **kw):
            super().__init__(**kw)
            self.out_px = int(out_px)
            self.shift_px = float(shift_px)
            self.scale_jitter = float(scale_jitter)
            self.seed_gen = keras.random.SeedGenerator(1234)

        def call(self, x, training=None):
            x = ops.cast(x, "float32")
            size = x.shape[1]
            if training:
                nb = ops.shape(x)[0]
                u = keras.random.uniform((nb, 5), seed=self.seed_gen)
                theta = u[:, 0] * (2.0 * math.pi)
                s = 1.0 + (2.0 * u[:, 1] - 1.0) * self.scale_jitter
                f = ops.where(u[:, 2] < 0.5, -1.0, 1.0)
                tx = (2.0 * u[:, 3] - 1.0) * self.shift_px
                ty = (2.0 * u[:, 4] - 1.0) * self.shift_px
                c = (size - 1) / 2.0
                cos, sin = ops.cos(theta), ops.sin(theta)
                a0 = s * f * cos
                a1 = -s * sin
                b0 = s * f * sin
                b1 = s * cos
                a2 = c - a0 * c - a1 * c + tx
                b2 = c - b0 * c - b1 * c + ty
                z = ops.zeros_like(a0)
                t = ops.cast(ops.stack([a0, a1, a2, b0, b1, b2, z, z], axis=1), "float32")
                x = ops.image.affine_transform(x, t, interpolation="bilinear", fill_mode="reflect",
                                               data_format="channels_last")
            o = (size - self.out_px) // 2
            return x[:, o:o + self.out_px, o:o + self.out_px, :]

        def compute_output_shape(self, input_shape):
            return (input_shape[0], self.out_px, self.out_px, input_shape[-1])

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(CACHE_PX, CACHE_PX, 3), dtype="uint8")
    shift_px = SHIFT_FRAC * CACHE_PX / CACHE_FRAC
    x = GpuAugment(INPUT_PX, shift_px, SCALE_JITTER, dtype="float32", name="gpu_augment")(inp)
    x = backbone(x)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    p = np.clip(np.asarray(answer_means, np.float64), 1e-3, 1 - 1e-3)
    bias = np.log(p / (1 - p)).astype(np.float32)
    out = keras.layers.Dense(30, activation="sigmoid", dtype="float32",
                             bias_initializer=keras.initializers.Constant(bias), name="answers")(x)
    return keras.Model(inp, out, name="convnext_tiny_votes_cache")


def _dihedral(x):
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        views.append(r)
        views.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(views, axis=0))


def train(ctx):
    import jax
    import jax.numpy as jnp
    import keras

    keras.utils.set_random_seed(0)
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, np.float32)
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    cache, cache_path = open_cache(n)

    stop = threading.Event()
    filled_rows = np.zeros(n, np.int64)
    state = {"filled": 0, "done": False}
    fresh_q = queue.Queue(maxsize=FRESH_QUEUE)
    cache_q = queue.Queue(maxsize=CACHE_QUEUE)

    def chunk_source():
        rng = np.random.default_rng(0)
        if cache is not None:
            order = rng.permutation(n)
            for lo in range(0, n, BATCH):
                yield order[lo:lo + BATCH]
        else:
            while True:
                order = rng.permutation(n)
                for lo in range(0, n - BATCH + 1, BATCH):
                    yield order[lo:lo + BATCH]

    def filler():
        try:
            chunks = chunk_source()
            pending = deque()
            while not stop.is_set():
                while len(pending) < AHEAD:
                    rows = next(chunks, None)
                    if rows is None:
                        break
                    pending.append((rows, pool.apply_async(_load_crops, (rows,))))
                if not pending:
                    break
                rows, res = pending.popleft()
                x = None
                while not stop.is_set():
                    try:
                        x = res.get(timeout=0.5)
                        break
                    except multiprocessing.TimeoutError:
                        continue
                if x is None:
                    break
                if cache is not None:
                    cache[rows] = x
                    k = state["filled"]
                    filled_rows[k:k + len(rows)] = rows
                    state["filled"] = k + len(rows)
                    if len(rows) == BATCH:
                        try:
                            fresh_q.put_nowait((x, targets[rows]))
                        except queue.Full:
                            pass
                elif len(rows) == BATCH:
                    while not stop.is_set():
                        try:
                            fresh_q.put((x, targets[rows]), timeout=0.5)
                            break
                        except queue.Full:
                            continue
        finally:
            state["done"] = True

    def sampler():
        if cache is None:
            return
        srng = np.random.default_rng(1)
        perm, pos = None, 0
        while not stop.is_set():
            k = state["filled"]
            if k < MIN_CACHED:
                if state["done"] and k < BATCH:
                    return
                if not state["done"]:
                    time.sleep(0.05)
                    continue
            if state["done"]:
                if perm is None or pos + BATCH > len(perm):
                    perm, pos = srng.permutation(filled_rows[:k]), 0
                rows = perm[pos:pos + BATCH]
                pos += BATCH
            else:
                rows = filled_rows[srng.integers(0, k, BATCH)]
            rows = np.sort(rows)
            item = (np.asarray(cache[rows]), targets[rows])
            while not stop.is_set():
                try:
                    cache_q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue

    threads = [threading.Thread(target=filler, daemon=True), threading.Thread(target=sampler, daemon=True)]
    for t in threads:
        t.start()

    try:
        keras.mixed_precision.set_global_policy("mixed_float16")
        model = build_model(ctx.answer_means)
        opt = keras.optimizers.AdamW(learning_rate=PEAK_LR * 0.01, weight_decay=WEIGHT_DECAY)
        try:
            opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
        except Exception:
            pass
        model.compile(optimizer=opt, loss=masked_mse)

        @jax.jit
        def ema_update(ema, params, decay):
            return [e * decay + (1.0 - decay) * p.astype(jnp.float32) for e, p in zip(ema, params)]

        tvars = model.trainable_variables
        ema = None
        decay = 0.99
        step = 0
        rate_mark = None

        t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
        while ctx.time_left() > STOP_MARGIN:
            item = None
            while item is None and ctx.time_left() > STOP_MARGIN:
                for q in (fresh_q, cache_q):
                    try:
                        item = q.get_nowait()
                        break
                    except queue.Empty:
                        pass
                if item is None:
                    if state["done"] and cache is None and fresh_q.empty():
                        raise RuntimeError("the loader thread stopped")
                    time.sleep(0.002)
            if item is None:
                break
            x, y = item

            frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
            lr = PEAK_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
            opt.learning_rate = float(lr)
            logs = model.train_on_batch(x, y, return_dict=True)
            step += 1
            ctx.step(len(x), float(logs["loss"]))

            if step == 20:
                rate_mark = (ctx.time_left(), step)
            if frac >= EMA_START and step % EMA_EVERY == 0:
                if ema is None:
                    total_steps = None
                    if rate_mark is not None:
                        dt = rate_mark[0] - ctx.time_left()
                        if dt > 1.0:
                            total_steps = (step - rate_mark[1]) / dt * t_avail
                    if total_steps is None:
                        total_steps = 2.0 * step
                    decay = 1.0 - EMA_EVERY / max(EMA_WINDOW * total_steps, 10.0 * EMA_EVERY)
                    decay = float(min(max(decay, 0.9), 0.9999))
                    ema = [jnp.array(v.value, dtype=jnp.float32) for v in tvars]
                else:
                    ema = ema_update(ema, [v.value for v in tvars], jnp.float32(decay))
    finally:
        stop.set()
        pool.terminate()
        for t in threads:
            t.join(timeout=2.0)
        cache = None
        if cache_path is not None:
            try:
                os.remove(cache_path)
            except Exception:
                pass

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    model.predict_on_batch(np.zeros((8 * BATCH, CACHE_PX, CACHE_PX, 3), np.uint8))

    def predict(images):
        x = np.stack([crop_image(im) for im in images])
        n_img = len(x)
        if n_img < BATCH:
            x = np.concatenate([x, np.zeros((BATCH - n_img,) + x.shape[1:], np.uint8)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, 30).mean(0)
        return np.clip(p, 0.0, 1.0)[:n_img]

    return {"predict": predict, "model": model}
