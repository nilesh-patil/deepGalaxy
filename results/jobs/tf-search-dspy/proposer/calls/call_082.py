"""Polar tokenisation on top of the current best file (80cf30826068, validation RMSE 0.1829).

The ONE change: the pixel grid the tokens are cut from. The best file cuts its tokens from the central 128 px
square of the half-resolution image (2x2 block average of the 424 px jpeg) and augments with the 8 dihedral
symmetries. Here that square is replaced by a polar resampling of a disc centred on the galaxy:
  * 128 radius rows, linearly spaced from 0 to 72 half-resolution pixels (a disc of 144 half-res px across, which
    has the same area as the 128 px square, so the field of view is about the same), by 128 angle columns over
    the full circle. Each sample is bilinear from the half-resolution image; along the angle each column is the
    mean of 2 sub-samples, so the outer rings are not aliased. The tables are computed once per loader process
    and applied with plain numpy gathers, on the CPU, before the cache is written.
  * A rotation of the galaxy becomes a cyclic shift along the angle axis and a mirror image becomes a reversal
    of it. Augmentation is therefore a random cyclic roll by any of the 128 angle steps (continuous rotation in
    2.8 degree steps instead of 4 right angles) and a random reversal, two numpy slice copies per image.
  * Test-time augmentation: 8 views (rolls of 0, 90, 180, 270 degrees, each with and without the reversal),
    mean of the predicted fractions, as in the best file.
The cached view is still 128 x 128 x 3 uint8 (rows = radius, columns = angle), so the cache, the throughput and
the network are unchanged. Shifted patch tokenisation is kept, adapted to the polar grid: the view plus 4 copies
shifted by half a patch (8 samples) diagonally, the angle shift cyclic (ops.roll) and the radius shift padded with
zeros; 15 channels; the 16 x 16 patches (3840 numbers) are flattened with plain reshapes, layer-normed and taken
to the model width by ONE Dense layer. 8 radius bands x 8 angle sectors of 45 degrees = 64 tokens, learned
positions (one per band and sector), as before.

Why: the lessons so far say the network is short of steps and signal, not overfitting, and that throughput is
what pays. A galaxy has no preferred orientation; on a polar grid that symmetry is a shift along one axis of the
sequence, so augmentation covers all rotations at no cost in steps, and spiral arms and rings (the worst
questions: spiral-winding about 0.28, has-spiral-arms and spiral-arm-count about 0.21) become near-straight
oblique and horizontal structures inside the tokens. The sequence length stays 64.

Unchanged from the best file: per-question softmax with cross-entropy against the vote fractions of the asked
questions; 6 pre-norm blocks of width 192, 3 heads, MLP 768, final layer norm, mean over the tokens; AdamW (weight
decay 0.05), batch 128, warm-up to 5e-4 over 5% of the budget then cosine to zero; bf16 mixed precision with uint8
batches cast inside the model and the output layer in float32; a spawn pool of 7 loader processes writing a uint8
memmap cache during the first pass, then 5 sampler threads reading it.
"""

import multiprocessing
import os
import queue
import shutil
import tempfile
import threading
from collections import deque

import numpy as np

IDEA = "polar grid: 128 radii x 128 angles of a 144 px disc around the centre, so rotation = cyclic roll along angle; random roll+reversal aug, shifted patches, rest as best"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 144
LOSS = "cross-entropy per asked question between its softmax and the vote fractions, mean over asked questions"
FORMULATION_INPUT = "half-res image resampled on a polar grid (128 radii to 72 px x 128 angles), plus 4 half-patch diagonal shifts (angle cyclic), 8x8 patches of 16, one Dense, learned positions"
FORMULATION_OUTPUT = "one softmax per question from the mean of the 64 output tokens, trained with cross-entropy against the vote fractions of asked questions"
OUTPUT_RULE = "the per-question softmax probabilities are the vote fractions, averaged over 8 test views (4 angle rolls x reversal)"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

N_RADII = 128          # rows of the polar view
N_ANGLES = 128         # columns of the polar view
SUPER = 2              # angle sub-samples averaged into one column
R_MAX = 72.0           # disc radius in half-resolution pixels
PATCH = 16
GRID = N_RADII // PATCH                # 8 radius bands, 8 angle sectors
SHIFT = PATCH // 2
CHANNELS = 3 * 5
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
WORKERS = 7
SAMPLERS = 5
AHEAD = 24


# --- polar resampling (numpy, CPU) ---
_TABLES = {}


def _polar_table(size):
    if size not in _TABLES:
        c = (size - 1) / 2.0
        r = (np.arange(N_RADII) + 0.5) / N_RADII * R_MAX
        a = 2.0 * np.pi * (np.arange(N_ANGLES * SUPER) + 0.5) / (N_ANGLES * SUPER)
        y = c + r[:, None] * np.sin(a)[None, :]
        x = c + r[:, None] * np.cos(a)[None, :]
        y0 = np.clip(np.floor(y), 0, size - 2).astype(np.int64)
        x0 = np.clip(np.floor(x), 0, size - 2).astype(np.int64)
        wy = np.clip(y - y0, 0.0, 1.0).astype(np.float32).reshape(-1, 1)
        wx = np.clip(x - x0, 0.0, 1.0).astype(np.float32).reshape(-1, 1)
        _TABLES[size] = ((y0 * size + x0).reshape(-1), wy, wx)
    return _TABLES[size]


def view(img):
    """The polar view of one 424 px image as a (radius 128, angle 128, 3) uint8 array."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    half = np.asarray(img.reduce(2))[:, :, :3]
    size = half.shape[0]
    idx, wy, wx = _polar_table(size)
    flat = half.reshape(-1, 3).astype(np.float32)
    p00 = flat[idx]
    p01 = flat[idx + 1]
    p10 = flat[idx + size]
    p11 = flat[idx + size + 1]
    top = p00 + (p01 - p00) * wx
    bot = p10 + (p11 - p10) * wx
    v = (top + (bot - top) * wy).reshape(N_RADII, N_ANGLES, SUPER, 3).mean(axis=2)
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)


def roll_views(x, shifts, flips):
    """Cyclic roll along the angle axis (a rotation) and optional reversal (a mirror image), per image."""
    out = np.empty_like(x)
    for b in range(len(x)):
        src = x[b, :, ::-1] if flips[b] else x[b]
        k = int(shifts[b])
        out[b, :, :N_ANGLES - k] = src[:, k:]
        out[b, :, N_ANGLES - k:] = src[:, :k]
    return out


def augment(x, rng):
    return roll_views(x, rng.integers(0, N_ANGLES, len(x)), rng.random(len(x)) < 0.5)


# --- loader processes ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_views(rows):
    return rows, np.stack([view(_SPLIT.image(int(i))) for i in rows])


def _sampler(mm, targets, n, q, stop, seed):
    rng = np.random.default_rng(seed)
    while not stop.is_set():
        rows = np.sort(rng.integers(0, n, BATCH))
        item = (augment(mm[rows], rng), targets[rows])
        while not stop.is_set():
            try:
                q.put(item, timeout=0.5)
                break
            except queue.Full:
                pass


def build_model(sizes):
    import keras
    from keras import layers, ops

    class PolarShiftedPatches(layers.Layer):
        """View plus 4 half-patch diagonal shifts (angle cyclic, radius zero-padded), cut into flat patches."""

        def call(self, x):
            def shift_radius(t, d):
                pad = ops.zeros_like(t[:, :abs(d)])
                if d > 0:
                    return ops.concatenate([pad, t[:, :-d]], axis=1)
                return ops.concatenate([t[:, -d:], pad], axis=1)

            views = [x]
            for dr, da in ((SHIFT, SHIFT), (SHIFT, -SHIFT), (-SHIFT, SHIFT), (-SHIFT, -SHIFT)):
                views.append(ops.roll(shift_radius(x, dr), da, axis=2))
            x = ops.concatenate(views, axis=-1)
            x = ops.reshape(x, (-1, GRID, PATCH, GRID, PATCH, CHANNELS))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, GRID * GRID, PATCH * PATCH * CHANNELS))

    class AddPositions(layers.Layer):
        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    class QuestionSoftmax(layers.Layer):
        def __init__(self, sizes, **kw):
            super().__init__(**kw)
            self.sizes = list(sizes)

        def call(self, logits):
            parts, lo = [], 0
            for s in self.sizes:
                parts.append(ops.softmax(logits[:, lo:lo + s], axis=-1))
                lo += s
            return ops.concatenate(parts, axis=-1)

    image = keras.Input((N_RADII, N_ANGLES, 3), dtype="uint8", name="polar_view")
    x = layers.Rescaling(1.0 / 255.0)(image)
    x = PolarShiftedPatches(name="polar_shifted_patches")(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_projection")(x)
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
    x = layers.GlobalAveragePooling1D()(x)
    logits = layers.Dense(sum(sizes), dtype="float32", name="answer_logits")(x)
    out = QuestionSoftmax(sizes, dtype="float32", name="answers")(logits)
    return keras.Model(image, out, name="polar_patch_encoder")


def make_loss(sizes):
    from keras import ops

    firsts = np.cumsum([0] + list(sizes[:-1])).astype("int32")

    def question_ce(y_true, y_pred):
        mask = ops.isfinite(y_true)
        t = ops.where(mask, y_true, 0.0)
        ce = -ops.sum(t * ops.log(ops.clip(y_pred, 1e-7, 1.0)))
        asked = ops.sum(ops.take(ops.cast(mask, "float32"), firsts, axis=1))
        return ce / ops.maximum(asked, 1.0)

    return question_ce


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    split = ctx.train_split()
    n = len(split)
    targets = np.asarray(split.targets, dtype=np.float32)
    sizes = [len(v) for v in ctx.questions.values()]
    stop_before = 15 if ctx.train_seconds >= 300 else 5

    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    cache_dir = tempfile.mkdtemp(prefix="polar_cache_")
    mm = np.memmap(os.path.join(cache_dir, "views.u8"), dtype=np.uint8, mode="w+",
                   shape=(n, N_RADII, N_ANGLES, 3))
    stop = threading.Event()
    threads = []
    q = queue.Queue(maxsize=32)
    rng = np.random.default_rng(1)

    try:
        order = np.random.default_rng(0).permutation(n)
        chunks = [np.sort(order[lo:lo + BATCH]) for lo in range(0, n, BATCH)]
        pending = deque()
        nxt = 0
        while nxt < len(chunks) and len(pending) < AHEAD:
            pending.append(pool.apply_async(_load_views, (chunks[nxt],)))
            nxt += 1

        model = build_model(sizes)
        model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                      loss=make_loss(sizes))

        def step(x, y):
            model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))

        # first pass: loader processes build the polar views, which are written to the cache and trained on
        while pending and ctx.time_left() > stop_before:
            rows, views = pending.popleft().get()
            if nxt < len(chunks):
                pending.append(pool.apply_async(_load_views, (chunks[nxt],)))
                nxt += 1
            mm[rows] = views
            if len(rows) == BATCH:
                step(augment(views, rng), targets[rows])
        first_pass_done = not pending
        pool.terminate()

        # later passes: sampler threads read random batches from the cache
        if first_pass_done and ctx.time_left() > stop_before:
            for s in range(SAMPLERS):
                t = threading.Thread(target=_sampler, args=(mm, targets, n, q, stop, 100 + s), daemon=True)
                t.start()
                threads.append(t)
            while ctx.time_left() > stop_before:
                x, y = q.get(timeout=60)
                step(x, y)
    finally:
        stop.set()
        pool.terminate()
        for t in threads:
            t.join(timeout=2)
        del mm
        shutil.rmtree(cache_dir, ignore_errors=True)

    tta = [(k, f) for k in (0, 32, 64, 96) for f in (False, True)]

    def predict(images):
        x = np.stack([view(im) for im in images])
        m = len(x)
        if m < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - m,) + x.shape[1:], np.uint8)])
        allv = np.concatenate([roll_views(x, np.full(PREDICT_BATCH, k), np.full(PREDICT_BATCH, f))
                               for k, f in tta])
        p = np.asarray(model.predict_on_batch(allv), dtype=np.float64)
        p = p.reshape(len(tta), PREDICT_BATCH, -1).mean(axis=0)[:m]
        return np.clip(p, 0.0, 1.0)

    return {"predict": predict, "model": model}
